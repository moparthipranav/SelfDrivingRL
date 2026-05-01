class PythonBridgeController {
    constructor(simulation, options = {}) {
        this.simulation = simulation;
        this.baseUrl = options.baseUrl || "http://127.0.0.1:8765";
        this.pollDelayMs = options.pollDelayMs || 60;
        this.running = false;
        this.policyRequestInFlight = false;
    }

    start() {
        if (this.running) {
            return;
        }
        this.running = true;
        this.#pollLoop();
    }

    async #pollLoop() {
        while (this.running) {
            try {
                const response = await fetch(`${this.baseUrl}/bridge/command`);
                const command = await response.json();

                if (command.type === "reset") {
                    const result = this.simulation.resetForPython();
                    await this.#submitResult(command.commandId, result);
                    continue;
                }

                if (command.type === "step") {
                    const result = this.simulation.stepForPython(command.action);
                    await this.#submitResult(command.commandId, result);
                    continue;
                }
            } catch (error) {
                const status = document.getElementById("status");
                if (status) {
                    status.textContent = "Waiting for Python bridge at http://127.0.0.1:8765";
                }
            }

            await this.#sleep(this.pollDelayMs);
        }
    }

    async #submitResult(commandId, result) {
        await fetch(`${this.baseUrl}/bridge/result`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                commandId,
                ...result
            })
        });
    }

    async requestPolicyAction(state) {
        if (this.policyRequestInFlight) {
            return null;
        }

        this.policyRequestInFlight = true;
        try {
            const response = await fetch(`${this.baseUrl}/policy/action`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({ state })
            });

            if (!response.ok) {
                return null;
            }

            return await response.json();
        } finally {
            this.policyRequestInFlight = false;
        }
    }

    #sleep(ms) {
        return new Promise(resolve => setTimeout(resolve, ms));
    }
}
