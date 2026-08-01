async function checkAircraft() {
    let id = document.getElementById("aircraftId").value.trim();
    let resultDiv = document.getElementById("result");

    // Input validation
    if (!id) {
        resultDiv.innerHTML = "⚠ Please enter Aircraft ID";
        resultDiv.className = "result-box";
        return;
    }

    // Show loading
    resultDiv.innerHTML = "⏳ Analyzing...";
    resultDiv.className = "result-box";

    try {
        let response = await fetch("http://127.0.0.1:5000/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ aircraft_id: id })
        });

        // Check HTTP error
        if (!response.ok) {
            throw new Error("Server response error");
        }

        let data = await response.json();

        // If backend returns error
        if (data.error) {
            resultDiv.innerHTML = "❌ " + data.error;
            return;
        }

        // ✅ NORMAL CASE
        if (data.label === "Normal") {
            resultDiv.className = "result-box normal";
            resultDiv.innerHTML = `
                <h3>✅ Normal Aircraft</h3>
                <p><b>ID:</b> ${data.aircraft_id}</p>
            `;
        }

        // 🔴 ANOMALY CASE
        else {
            let reasonsHTML = "";

            if (data.reasons && data.reasons.length > 0) {
                reasonsHTML = data.reasons.map(r => `<li>${r}</li>`).join("");
            } else {
                reasonsHTML = "<li>General abnormal behavior</li>";
            }

            // Optional deviation display
            let deviationHTML = "";
            if (data.deviation) {
                deviationHTML = Object.entries(data.deviation)
                    .map(([key, value]) => `<li>${key}: ${value}</li>`)
                    .join("");
            }

            resultDiv.className = "result-box anomaly";
            resultDiv.innerHTML = `
                <h3>⚠ Anomaly Detected</h3>
                <p><b>ID:</b> ${data.aircraft_id}</p>

                <p><b>Reasons:</b></p>
                <ul>${reasonsHTML}</ul>

                <p><b>Deviation:</b></p>
                <ul>${deviationHTML}</ul>
            `;
        }

    } catch (error) {
        console.error(error);
        resultDiv.className = "result-box";
        resultDiv.innerHTML = "❌ Cannot connect to server. Check Flask is running.";
    }
}