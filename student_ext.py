import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Lasso
from sklearn.mixture import GaussianMixture
from sklearn.metrics import mean_absolute_error, mean_squared_error

import warnings
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message="DataFrameGroupBy.apply"
)



SEED = 40496259


class Student:
    """
    Baseline + GMM Regime-Aware Forecasting Model
    """

    def __init__(
        self,
        horizon=5,
        step=10,
        start_date="2015-01-01",
        end_date="2019-12-31",
        tickers=None,
        n_components_pls=5,
        n_regimes=3
    ):
        self.horizon = horizon
        self.step = step
        self.start_date = start_date
        self.end_date = end_date
        self.tickers = tickers
        self.n_components_pls = n_components_pls
        self.n_regimes = n_regimes

        self.feature_cols = [
            'log_return','mom_5','vol_5','mom_10','vol_10',
            'mom_20','vol_20','rsi_14','sma_dist_10','sma_dist_20',
            'lag_1','lag_2','lag_3','lag_5',
            'macd','macd_signal','macd_hist',
            'bb_upper','bb_lower','bb_bandwidth','Volume_Ratio'
        ]

        self.regime_features = [
            'log_return','vol_20','mom_20','rsi_14','bb_bandwidth','Volume_Ratio'
        ]


    # Feature Engineering
    def compute_features(self, prices: pd.DataFrame) -> pd.DataFrame:

        prices = prices.copy()

        prices['log_return'] = prices.groupby('ticker')['close'] \
            .transform(lambda x: np.log(x / x.shift(1)))

        for w in [5, 10, 20]:
            prices[f'mom_{w}'] = prices.groupby('ticker')['log_return'] \
                .transform(lambda x: x.rolling(w).mean())
            prices[f'vol_{w}'] = prices.groupby('ticker')['log_return'] \
                .transform(lambda x: x.rolling(w).std())

        def compute_rsi(x, window=14):
            delta = x.diff()
            gain = delta.clip(lower=0)
            loss = -delta.clip(upper=0)
            avg_gain = gain.ewm(alpha=1/window, adjust=False).mean()
            avg_loss = loss.ewm(alpha=1/window, adjust=False).mean()
            rs = avg_gain / avg_loss.replace(0, np.nan)
            return (1 - (1 / (1 + rs))).fillna(0.5)

        prices['rsi_14'] = prices.groupby('ticker')['close'].transform(compute_rsi)

        for w in [10, 20]:
            sma = prices.groupby('ticker')['close'].transform(lambda x: x.rolling(w).mean())
            prices[f'sma_dist_{w}'] = (prices['close'] - sma) / sma

        for lag in [1, 2, 3, 5]:
            prices[f'lag_{lag}'] = prices.groupby('ticker')['log_return'].shift(lag)

        def compute_macd(df):
            ema12 = df['close'].ewm(span=12, adjust=False).mean()
            ema26 = df['close'].ewm(span=26, adjust=False).mean()
            macd = ema12 - ema26
            signal = macd.ewm(span=9, adjust=False).mean()
            return macd, signal, macd - signal

        prices[['macd','macd_signal','macd_hist']] = \
            prices.groupby('ticker', group_keys=False) \
                  .apply(lambda x: pd.DataFrame(
                      np.column_stack(compute_macd(x)), index=x.index))

        prices['bb_upper'] = prices['mom_20'] + 2 * prices['vol_20']
        prices['bb_lower'] = prices['mom_20'] - 2 * prices['vol_20']
        prices['bb_bandwidth'] = (prices['bb_upper'] - prices['bb_lower']) / prices['mom_20']

        prices['up_vol'] = np.where(prices['close'] > prices['close'].shift(1), prices['volume'], 0)
        prices['down_vol'] = np.where(prices['close'] < prices['close'].shift(1), prices['volume'], 0)

        prices['up_vol_rolling'] = prices['up_vol'].rolling(20).sum()
        prices['down_vol_rolling'] = prices['down_vol'].rolling(20).sum()
        prices['Volume_Ratio'] = prices['up_vol_rolling'] / prices['down_vol_rolling']

        prices = prices.groupby('ticker', group_keys=False).apply(lambda x: x.dropna())
        return prices.reset_index(drop=True)


    # Regime Detection (GMM)
    def detect_regimes(self, prices: pd.DataFrame) -> pd.DataFrame:

        regime_df = prices.groupby('date')[self.regime_features].mean().dropna().reset_index()

        scaler = StandardScaler()
        X = scaler.fit_transform(regime_df[self.regime_features])

        gmm = GaussianMixture(
            n_components=self.n_regimes,
            covariance_type='full',
            random_state=SEED
        )

        regime_df['regime'] = gmm.fit_predict(X)

        prices = prices.merge(regime_df[['date','regime']], on='date', how='left')
        prices = prices.dropna(subset=['regime'])

        prices['regime'] = prices['regime'].astype(int)
        prices = pd.get_dummies(prices, columns=['regime'], prefix='regime')

        return prices.reset_index(drop=True)


    # Model Evaluation (Walk-Forward)
    def evaluate(self, prices: pd.DataFrame, use_regime=True):

        feature_cols = self.feature_cols.copy()
        if use_regime:
            feature_cols += [c for c in prices.columns if c.startswith('regime_')]

        all_diracc, all_mae, all_rmse = [], [], []

        for t in self.tickers:

            df = prices[prices['ticker'] == t].sort_values('date')
            df = df[(df['date'] >= self.start_date) & (df['date'] <= self.end_date)]

            df['target'] = np.log(df['close'].shift(-self.horizon) / df['close'])
            df = df.dropna(subset=['target'])

            y_preds, y_trues = [], []

            for start in range(0, len(df) - self.horizon, self.step):

                train_idx = range(0, start)
                test_idx = range(start, min(start + self.step, len(df) - self.horizon))

                if len(train_idx) < 30:
                    continue

                X_train = df.iloc[train_idx][feature_cols].values
                y_train = df.iloc[train_idx]['target'].values
                X_test = df.iloc[test_idx][feature_cols].values
                y_test = df.iloc[test_idx]['target'].values

                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_test = scaler.transform(X_test)

                pls = PLSRegression(n_components=self.n_components_pls)
                X_train_pls = pls.fit_transform(X_train, y_train)[0]
                X_test_pls = pls.transform(X_test)

                model = Lasso(alpha=0.01, random_state=SEED)
                model.fit(X_train_pls, y_train)

                y_preds.extend(model.predict(X_test_pls))
                y_trues.extend(y_test)

            y_preds = np.array(y_preds)
            y_trues = np.array(y_trues)

            mask = np.abs(y_trues) > 1e-6
            diracc = np.mean(np.sign(y_preds[mask]) == np.sign(y_trues[mask]))
            mae = mean_absolute_error(y_trues, y_preds)
            rmse = np.sqrt(mean_squared_error(y_trues, y_preds))

            print(f"\nTicker: {t}")
            print(f"DirAcc: {diracc:.4f}")
            print(f"MAE: {mae:.6f}")
            print(f"RMSE: {rmse:.6f}")


            all_diracc.append(diracc)
            all_mae.append(mae)
            all_rmse.append(rmse)

        mean_diracc = np.mean(all_diracc)
        mean_mae = np.mean(all_mae)
        mean_rmse = np.mean(all_rmse)

        print(f"\nMean Directional Accuracy: {mean_diracc:.4f}")
        print(f"Mean MAE: {mean_mae:.4f}")
        print(f"Mean RMSE: {mean_rmse:.4f}")


def main():

    prices = pd.read_csv("./prices2.csv", parse_dates=["date"])

    model = Student(
        horizon=5,
        step=10,
        start_date="2015-01-01",
        end_date="2019-12-31",
        tickers=['XLE','XLF','XLI','XLK','XLP','XLV'],
        n_components_pls=5,
        n_regimes=3
    )

    prices = model.compute_features(prices)
    prices = model.detect_regimes(prices)

    print("\n###################Baseline Results###################")
    print(model.evaluate(prices, use_regime=False))

    print("\n###################Regime-Aware Results###################")
    print(model.evaluate(prices, use_regime=True))


if __name__ == "__main__":
    main()
