
const API_URL = "";

const form = document.getElementById("predictionForm");
const resultCard = document.getElementById("result");
const resultText = document.getElementById("resultText");
const probabilityText = document.getElementById("probabilityText");
const probabilityFill = document.getElementById("probabilityFill");
const message = document.getElementById("message");
const predictButton = document.getElementById("predictButton");

form.addEventListener("submit", async function (event) {
    event.preventDefault();

    message.textContent = "Predicting passenger survival...";
    resultCard.hidden = true;

    predictButton.disabled = true;
    predictButton.textContent = "Please wait...";

    const passenger = {
        pclass: Number(document.getElementById("pclass").value),
        sex: document.getElementById("sex").value,
        age: Number(document.getElementById("age").value),
        sibsp: Number(document.getElementById("sibsp").value),
        parch: Number(document.getElementById("parch").value),
        fare: Number(document.getElementById("fare").value),
        embarked: document.getElementById("embarked").value,
        alone: Number(document.getElementById("alone").value)
    };

    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                "Accept": "application/json"
            },
            body: JSON.stringify(passenger)
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Prediction request failed."
            );
        }

        resultText.textContent = data.result;

        const probability = Number(data.survival_probability);

        probabilityText.textContent = `${probability}%`;
        probabilityFill.style.width = `${probability}%`;

        resultCard.hidden = false;
        message.textContent = "Prediction completed successfully.";

        resultCard.scrollIntoView({
            behavior: "smooth",
            block: "center"
        });

    } catch (error) {
        message.textContent =
            "Unable to connect to the prediction API: " +
            error.message;

    } finally {
        predictButton.disabled = false;
        predictButton.textContent = "Predict Survival";
    }
});
