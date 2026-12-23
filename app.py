import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.title("実験データ分析アシスタント (試作版)")
st.write("CSVファイルをアップロードすると、基本統計量とグラフを自動計算します。")

# サンプルデータを使うか、CSVをアップロードするか選べるようにする
use_sample = st.checkbox("サンプルデータ（セラミックス実験）を使って試す", value=True)
uploaded_file = st.file_uploader("または、自分のCSVファイルをアップロードしてください", type=["csv"])

df = None
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
elif use_sample:
    data = {
        "Temp_C": [1100, 1150, 1200, 1250, 1300, 1350, 1400],
        "Density_gcm3": [3.50, 3.62, 3.75, 3.84, 3.88, 3.89, 3.87],
        "Strength_MPa": [180, 210, 245, 275, 295, 305, 290]
    }
    df = pd.DataFrame(data)

if df is not None:
    st.subheader("1. 読み込んだデータ")
    st.dataframe(df)

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(num_cols) >= 2:
        st.subheader("2. 基本統計量（平均・中央値・標準偏差）")
        stats_df = pd.DataFrame({
            "平均値": df[num_cols].mean(),
            "中央値": df[num_cols].median(),
            "標準偏差": df[num_cols].std()
        })
        st.dataframe(stats_df)

        st.subheader("3. グラフと相関・回帰分析")
        col1, col2 = st.columns(2)
        with col1:
            x_col = st.selectbox("横軸 (X) を選択", num_cols, index=0)
        with col2:
            y_col = st.selectbox("縦軸 (Y) を選択", num_cols, index=len(num_cols)-1)

        if x_col == y_col:
            st.info("横軸と縦軸には別々の項目を選んでください。")
        else:
            clean_df = df[[x_col, y_col]].dropna()
            if len(clean_df) >= 2:
                x = clean_df.iloc[:, 0]
                y = clean_df.iloc[:, 1]
                r = x.corr(y)
                r2 = r ** 2
                a, b = np.polyfit(x, y, 1)

                st.write(f"**相関係数 r:** `{r:.3f}` / **決定係数 R²:** `{r2:.3f}`")
                st.write(f"**回帰直線:** `y = {a:.3f}x + ({b:.3f})`")

                fig, ax = plt.subplots()
                ax.scatter(x, y, color="blue", s=80, label="Data")
                x_line = np.linspace(x.min(), x.max(), 100)
                ax.plot(x_line, a * x_line + b, color="red", linestyle="--", label="Regression Line")
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
                ax.set_title(f"{x_col} vs {y_col}")
                ax.legend()
                ax.grid(True)
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.warning("有効なデータ行が2行以上必要です。")
    else:
        st.warning("グラフを描くには、数値の列が2つ以上必要です。")
