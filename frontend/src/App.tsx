import React, { useState } from "react";
import Register from "./components/Register";
import Verify from "./components/Verify";
import ContinuousDetection from "./components/ContinuousDetection";

function App() {
  const [page, setPage] = useState<"register" | "verify" | "continuous">("continuous");

  return (
    <div className="min-h-screen bg-gray-900 text-white">
      <div className="container mx-auto px-4 py-6">
        <div className="text-center mb-8">
          <h1 className="text-4xl font-bold mb-2">Face Attendance System</h1>
          <p className="text-gray-400">Real-time face recognition with emotion & liveness detection</p>
        </div>

        <div className="flex gap-4 mb-8 justify-center">
          <button
            onClick={() => setPage("continuous")}
            className={`px-6 py-3 rounded-lg font-medium transition ${
              page === "continuous"
                ? "bg-blue-600 text-white"
                : "bg-gray-800 text-gray-400 hover:bg-gray-700"
            }`}
          >
            Continuous Detection
          </button>
          <button
            onClick={() => setPage("verify")}
            className={`px-6 py-3 rounded-lg font-medium transition ${
              page === "verify"
                ? "bg-green-600 text-white"
                : "bg-gray-800 text-gray-400 hover:bg-gray-700"
            }`}
          >
            Attendance Check
          </button>
          <button
            onClick={() => setPage("register")}
            className={`px-6 py-3 rounded-lg font-medium transition ${
              page === "register"
                ? "bg-purple-600 text-white"
                : "bg-gray-800 text-gray-400 hover:bg-gray-700"
            }`}
          >
            Register Employee
          </button>
        </div>

        {page === "continuous" && <ContinuousDetection />}
        {page === "verify" && <Verify />}
        {page === "register" && <Register />}
      </div>
    </div>
  );
}

export default App;