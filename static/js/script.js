
// FinGuard AI - Global JavaScript

// 1. API request handler
async function fetchAPI(url, options = {}) {
    const response = await fetch(url, options);

    const data = await response.json();

    if (!response.ok) {
        throw new Error(
            data.error || data.message || "Request failed"
        );
    }

    return data;
}


// 2. Check system health
async function checkSystemHealth() {

    const status = document.getElementById("systemStatus");

    if (!status) return;

    try {

        const data = await fetchAPI("/api/health");

        if (data.status === "success") {

            status.textContent = "● System Online";
            status.classList.remove("offline");
            status.classList.add("online");

        } else {

            throw new Error("System unavailable");

        }

    } catch (error) {

        status.textContent = "● System Offline";
        status.classList.remove("online");
        status.classList.add("offline");

        console.error(error);
    }
}


// 3. Format numerical values
function formatNumber(value) {

    return Number(value || 0).toLocaleString("en-US");

}


// 4. Format transaction amounts
function formatAmount(value) {

    return Number(value || 0).toFixed(2);

}


// 5. Format percentages
function formatPercentage(value) {

    return Number(value || 0).toFixed(2) + "%";

}


// 6. Create risk badges
function riskBadge(level) {

    const allowed = ["Low", "Medium", "High", "Critical"];

    const safeLevel = allowed.includes(level)
        ? level
        : "Unknown";

    return `<span class="badge ${safeLevel.toLowerCase()}">
                ${safeLevel}
            </span>`;

}


// 7. Create transaction status badges
function statusBadge(status) {

    const isFraud = status === "Fraudulent";

    return isFraud
        ? '<span class="badge fraudulent">Fraudulent</span>'
        : '<span class="badge legitimate">Legitimate</span>';

}


// 8. Chart.js global settings
if (typeof Chart !== "undefined") {

    Chart.defaults.color = "#94a3b8";

    Chart.defaults.borderColor = "#263449";

    Chart.defaults.font.family = "Segoe UI";

}


// 9. Initialize application
document.addEventListener("DOMContentLoaded", () => {

    checkSystemHealth();

    setInterval(checkSystemHealth, 30000);

    console.log("FinGuard AI initialized successfully");

});
