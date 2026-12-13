import os
import io
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from clustering_engine import (
    DEFAULT_CSV,
    run_clustering_analysis,
    generate_clustering_excel_report,
)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "data")
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

STATE = {
    "csv_path": DEFAULT_CSV,
    "n_clusters": 4,
    "covariance_type": "full",
    "analysis": None,
}


def get_analysis(force=False):
    if STATE["analysis"] is None or force:
        STATE["analysis"] = run_clustering_analysis(
            csv_path=STATE["csv_path"],
            n_clusters=STATE["n_clusters"],
            covariance_type=STATE["covariance_type"],
        )
    return STATE["analysis"]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/state", methods=["GET"])
def api_state():
    return jsonify(get_analysis())


@app.route("/api/recluster", methods=["POST"])
def api_recluster():
    payload = request.get_json(silent=True) or {}
    STATE["n_clusters"] = int(payload.get("n_clusters", STATE["n_clusters"]))
    STATE["covariance_type"] = payload.get("covariance_type", STATE["covariance_type"])
    return jsonify(get_analysis(force=True))


@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    if not f.filename or not f.filename.lower().endswith(".csv"):
        return jsonify({"error": "Please upload a valid .csv dataset"}), 400
    fname = secure_filename(f.filename)
    path = os.path.join(app.config["UPLOAD_FOLDER"], fname)
    f.save(path)
    STATE["csv_path"] = path
    return jsonify(get_analysis(force=True))


@app.route("/download/excel")
def download_excel():
    res = get_analysis()
    buf = generate_clustering_excel_report(res)
    fname = f"KMeans_EM_Clustering_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx"
    return send_file(
        buf,
        as_attachment=True,
        download_name=fname,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.route("/download/html_report")
def download_html_report():
    res = get_analysis()
    html_str = render_template("report_export.html", r=res, generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"))
    mem = io.BytesIO(html_str.encode("utf-8"))
    mem.seek(0)
    return send_file(
        mem,
        as_attachment=True,
        download_name="Unsupervised_Clustering_Report.html",
        mimetype="text/html",
    )


if __name__ == "__main__":
    print("Initializing K-Means & Expectation Maximization (GMM) Clustering Engine...")
    get_analysis()
    app.run(host="127.0.0.1", port=5000, debug=False)
