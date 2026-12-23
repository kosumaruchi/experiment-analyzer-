import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io

st.title("実験データ分析アシスタント (v3)")
st.write("CSVアップロード、外れ値自動判定、屈曲点の自動検出、結果の保存ができます。")

# 1. データソースの選択
data_source = st.radio(
    "データの読み込み方法を選んでください",
    ["サンプル①：焼成温度・密度・強度（外れ値あり）",
     "サンプル②：ノイズ入り収縮曲線（屈曲点テスト用）",
     "自分のCSVファイルをアップロード"]
)

df = None
if data_source == "サンプル①：焼成温度・密度・強度（外れ値あり）":
    data = {
        "Sample_ID": ["S01", "S02", "S03", "S04", "S05", "S06"],
        "Density_gcm3": [3.85, 3.88, 3.82, 3.86, 3.84, 3.87],
        "Strength_MPa": [240, 255, 248, 252, 245, 999]
    }
    df = pd.DataFrame(data)
elif data_source == "サンプル②：ノイズ入り収縮曲線（屈曲点テスト用）":
    noise_level = st.slider("測定ノイズの大きさ（シミュレーション用）", 0.0, 1.5, 0.4, 0.1)
    np.random.seed(42)
    temp = np.linspace(600, 1400, 41)
    true_shrinkage = np.where(
        temp < 1050,
        0.002 * (temp - 600),
        0.002 * (1050 - 600) + 0.035 * (temp - 1050)
    )
    shrinkage = true_shrinkage + np.random.normal(0, noise_level, size=len(temp))
    df = pd.DataFrame({"Temp_C": temp, "Shrinkage_pct": np.round(shrinkage, 3)})
else:
    uploaded_file = st.file_uploader("CSVファイルを選択してください", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

# 2. データが読み込まれた後の処理
if df is not None:
    with st.expander("読み込んだデータ表を見る", expanded=False):
        st.dataframe(df)

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(num_cols) >= 2:
        col1, col2 = st.columns(2)
        with col1:
            x_col = st.selectbox("横軸 (X) を選択", num_cols, index=0)
        with col2:
            y_col = st.selectbox("縦軸 (Y) を選択", num_cols, index=len(num_cols)-1)

        if x_col == y_col:
            st.info("横軸と縦軸には別々の項目を選んでください。")
        else:
            clean_df = df[[x_col, y_col]].dropna().copy()

            # 外れ値（IQR法）の判定
            q1 = clean_df.iloc[:, 1].quantile(0.25)
            q3 = clean_df.iloc[:, 1].quantile(0.75)
            iqr = q3 - q1
            is_outlier = (clean_df.iloc[:, 1] < q1 - 1.5 * iqr) | (clean_df.iloc[:, 1] > q3 + 1.5 * iqr)

            remove_outliers = st.checkbox("外れ値（IQR法で自動検出）を除外して計算する", value=False)

            if remove_outliers:
                target_df = clean_df[~is_outlier]
                if is_outlier.sum() > 0:
                    st.success(f"外れ値を {int(is_outlier.sum())} 件除外しました。")
            else:
                target_df = clean_df

            default_mode_idx = 1 if "サンプル②" in data_source else 0
            mode = st.radio(
                "分析モードを選択",
                ["相関・回帰直線（線形）", "屈曲点（変化点）自動検出"],
                index=default_mode_idx,
                key=f"mode_{data_source}",
                horizontal=True
            )

            if len(target_df) >= 2:
                x = target_df.iloc[:, 0].values
                y = target_df.iloc[:, 1].values
                fig_to_save = None
                summary_df = None

                if mode == "相関・回帰直線（線形）":
                    r = np.corrcoef(x, y)[0, 1]
                    r2 = r ** 2
                    a, b = np.polyfit(x, y, 1)

                    m1, m2, m3 = st.columns(3)
                    m1.metric("相関係数 r", f"{r:.3f}")
                    m2.metric("決定係数 R²", f"{r2:.3f}")
                    m3.metric("傾き a", f"{a:.3f}")
                    st.write(f"**回帰式:** `y = {a:.3f}x + ({b:.3f})`")

                    fig, ax = plt.subplots()
                    if not remove_outliers and is_outlier.sum() > 0:
                        norm_df = clean_df[~is_outlier]
                        out_df = clean_df[is_outlier]
                        ax.scatter(norm_df.iloc[:, 0], norm_df.iloc[:, 1], color="blue", s=80, label="Normal")
                        ax.scatter(out_df.iloc[:, 0], out_df.iloc[:, 1], color="red", s=120, marker="X", label="Outlier")
                    else:
                        ax.scatter(x, y, color="blue", s=80, label="Data")

                    x_line = np.linspace(x.min(), x.max(), 100)
                    ax.plot(x_line, a * x_line + b, color="red", linestyle="--", label="Regression")
                    ax.set_xlabel(x_col)
                    ax.set_ylabel(y_col)
                    ax.set_title(f"{x_col} vs {y_col}")
                    ax.legend()
                    ax.grid(True)
                    st.pyplot(fig)
                    fig_to_save = fig

                    summary_df = pd.DataFrame([{
                        "分析モード": "相関・回帰分析",
                        "X軸": x_col,
                        "Y軸": y_col,
                        "データ数": len(target_df),
                        "外れ値除外": "あり" if remove_outliers else "なし",
                        "相関係数_r": round(r, 4),
                        "決定係数_R2": round(r2, 4),
                        "傾き_a": round(a, 4),
                        "切片_b": round(b, 4)
                    }])

                else:
                    if len(target_df) < 12:
                        st.warning("屈曲点を安定して検出するには、データが12点以上必要です（サンプル②でお試しください）。")
                    else:
                        sorted_df = target_df.sort_values(by=target_df.columns[0])
                        xs = sorted_df.iloc[:, 0].values
                        ys = sorted_df.iloc[:, 1].values

                        best_sse = float("inf")
                        best_params = None
                        for i in range(5, len(xs) - 5):
                            x1, y1 = xs[:i], ys[:i]
                            x2, y2 = xs[i:], ys[i:]
                            a1, b1 = np.polyfit(x1, y1, 1)
                            a2, b2 = np.polyfit(x2, y2, 1)
                            sse = np.sum((y1 - (a1 * x1 + b1))**2) + np.sum((y2 - (a2 * x2 + b2))**2)
                            if sse < best_sse:
                                best_sse = sse
                                best_params = (i, a1, b1, a2, b2)

                        best_i, a1, b1, a2, b2 = best_params
                        if abs(a1 - a2) < 1e-9:
                            st.warning("2つの直線の傾きがほぼ同じため、屈曲点が見つかりませんでした。")
                        else:
                            knee_x = (b2 - b1) / (a1 - a2)
                            knee_y = a1 * knee_x + b1
                            x_range = xs[-1] - xs[0]

                            if knee_x < xs[0] - 0.5 * x_range or knee_x > xs[-1] + 0.5 * x_range:
                                st.warning(f"明確な屈曲点がデータ範囲内に見つかりませんでした（計算上の交点: {knee_x:.2f}）。")
                            else:
                                st.metric("自動検出された屈曲点 (X座標)", f"{knee_x:.2f}")

                                fig, ax = plt.subplots()
                                ax.scatter(xs, ys, color="blue", alpha=0.6, label="Data")
                                x1_line = np.linspace(xs[0], max(xs[best_i], knee_x), 50)
                                x2_line = np.linspace(min(xs[best_i], knee_x), xs[-1], 50)
                                ax.plot(x1_line, a1 * x1_line + b1, color="red", linewidth=2, label="Line 1")
                                ax.plot(x2_line, a2 * x2_line + b2, color="green", linewidth=2, label="Line 2")
                                ax.axvline(knee_x, color="orange", linestyle="--", linewidth=2, label=f"Knee: {knee_x:.1f}")
                                ax.scatter([knee_x], [knee_y], color="orange", s=120, zorder=5, edgecolor="black")
                                ax.set_xlabel(x_col)
                                ax.set_ylabel(y_col)
                                ax.set_title(f"Bending Point Detection: {knee_x:.2f}")
                                ax.legend()
                                ax.grid(True)
                                st.pyplot(fig)
                                fig_to_save = fig

                                summary_df = pd.DataFrame([{
                                    "分析モード": "屈曲点自動検出",
                                    "X軸": x_col,
                                    "Y軸": y_col,
                                    "データ数": len(target_df),
                                    "屈曲点_X": round(knee_x, 3),
                                    "屈曲点_Y": round(knee_y, 3),
                                    "前半の傾き": round(a1, 5),
                                    "後半の傾き": round(a2, 5)
                                }])

                # 3. ダウンロードボタンの表示
                if fig_to_save is not None and summary_df is not None:
                    st.subheader("分析結果の保存")
                    dl_col1, dl_col2 = st.columns(2)

                    buf = io.BytesIO()
                    fig_to_save.savefig(buf, format="png", dpi=150, bbox_inches="tight")
                    plt.close(fig_to_save)

                    with dl_col1:
                        st.download_button(
                            label="グラフ画像をダウンロード (PNG)",
                            data=buf.getvalue(),
                            file_name="analysis_graph.png",
                            mime="image/png"
                        )

                    csv_data = summary_df.to_csv(index=False).encode("utf-8-sig")
                    with dl_col2:
                        st.download_button(
                            label="計算結果をダウンロード (CSV)",
                            data=csv_data,
                            file_name="analysis_result.csv",
                            mime="text/csv"
                        )
            else:
                st.warning("有効なデータが2点以上必要です。")
    else:
        st.warning("数値の列が2つ以上必要です。")
