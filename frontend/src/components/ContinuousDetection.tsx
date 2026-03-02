import React, { useState, useRef, useEffect } from "react";
import axios from "axios";

const ContinuousDetection: React.FC = () => {
  const [isActive, setIsActive] = useState(false);
  const [result, setResult] = useState<any>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const intervalRef = useRef<any>(null);

  useEffect(() => {
    if (isActive) {
      startCamera();
      intervalRef.current = setInterval(captureAndVerify, 3000);
    } else {
      stopCamera();
      if (intervalRef.current) clearInterval(intervalRef.current);
    }
    return () => {
      stopCamera();
      if (intervalRef.current) clearInterval(intervalRef.current);
    };
  }, [isActive]);

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: "user" },
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
    } catch (err) {
      console.error("Camera error:", err);
    }
  };

  const stopCamera = () => {
    if (videoRef.current?.srcObject) {
      const tracks = (videoRef.current.srcObject as MediaStream).getTracks();
      tracks.forEach((track) => track.stop());
    }
  };

  const captureAndVerify = async () => {
    if (!videoRef.current || !canvasRef.current) return;

    const canvas = canvasRef.current;
    const video = videoRef.current;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (ctx) ctx.drawImage(video, 0, 0);

    canvas.toBlob(async (blob) => {
      if (!blob) return;

      const formData = new FormData();
      formData.append("file", blob, "capture.jpg");

      try {
        const res = await axios.post("http://127.0.0.1:8000/verify", formData);
        setResult(res.data);
      } catch (err) {
        console.error("Verify error:", err);
      }
    }, "image/jpeg");
  };

  const getSpoofColor = (spoof: string) => {
    return spoof === "live" ? "text-green-400" : "text-red-400";
  };

  const getEmotionColor = (emotion: string) => {
    const colors: any = {
      Happy: "text-yellow-400",
      Neutral: "text-blue-400",
      Angry: "text-red-400",
      Sadness: "text-purple-400",
      Surprise: "text-pink-400",
      Fear: "text-orange-400",
      Disgust: "text-gray-400",
    };
    return colors[emotion] || "text-gray-400";
  };

  return (
    <div className="max-w-4xl mx-auto">
      <div className="bg-gray-800 rounded-lg overflow-hidden mb-6">
        <div className="relative aspect-video bg-black">
          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            className="w-full h-full object-cover"
          />
          <canvas ref={canvasRef} className="hidden" />

          {isActive && (
            <div className="absolute top-4 right-4">
              <div className="flex items-center gap-2 bg-black/70 px-3 py-2 rounded-full">
                <div className="w-2 h-2 bg-red-500 rounded-full animate-pulse" />
                <span className="text-sm">Live</span>
              </div>
            </div>
          )}

          {result && (
            <div className="absolute bottom-4 left-4 right-4 bg-black/70 backdrop-blur rounded-lg p-4">
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <p className="text-gray-400 text-sm mb-1">Name</p>
                  <p className="text-xl font-bold">{result.name || "Unknown"}</p>
                </div>
                {result.emotion && (
                  <div>
                    <p className="text-gray-400 text-sm mb-1">Emotion</p>
                    <p className={`text-xl font-bold ${getEmotionColor(result.emotion)}`}>
                      {result.emotion}
                    </p>
                  </div>
                )}
                {result.spoof && (
                  <div>
                    <p className="text-gray-400 text-sm mb-1">Liveness</p>
                    <p className={`text-xl font-bold ${getSpoofColor(result.spoof)}`}>
                      {result.spoof}
                    </p>
                  </div>
                )}
                {result.confidence !== undefined && (
                  <div>
                    <p className="text-gray-400 text-sm mb-1">Confidence</p>
                    <p className="text-xl font-bold text-blue-400">
                      {(result.confidence * 100).toFixed(1)}%
                    </p>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      <button
        onClick={() => setIsActive(!isActive)}
        className={`w-full py-3 px-6 rounded-lg font-medium transition ${
          isActive ? "bg-red-600 hover:bg-red-700" : "bg-blue-600 hover:bg-blue-700"
        }`}
      >
        {isActive ? "Stop Detection" : "Start Detection"}
      </button>

      <div className="mt-6 p-4 bg-gray-800 rounded-lg">
        <p className="text-sm text-gray-400">
          <strong className="text-white">Continuous Mode:</strong> Automatically detects faces every 2 seconds
        </p>
      </div>
    </div>
  );
};

export default ContinuousDetection;