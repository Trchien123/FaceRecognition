import React, { useState, useRef, useEffect } from "react";
import axios from "axios";

const Register: React.FC = () => {
  const [name, setName] = useState("");
  const [images, setImages] = useState<File[]>([]);
  const [message, setMessage] = useState("");
  const [isCapturing, setIsCapturing] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (isCapturing) {
      startCamera();
    } else {
      stopCamera();
    }
    return () => stopCamera();
  }, [isCapturing]);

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

  const handleCapture = () => {
    if (!videoRef.current || !canvasRef.current) return;

    const canvas = canvasRef.current;
    const video = videoRef.current;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (ctx) ctx.drawImage(video, 0, 0);

    canvas.toBlob((blob) => {
      if (blob) {
        const file = new File([blob], `capture_${Date.now()}.jpg`, { type: "image/jpeg" });
        setImages((prev) => [...prev, file]);
      }
    }, "image/jpeg");
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      setImages((prev) => [...prev, ...Array.from(e.target.files!)]);
    }
  };

  const handleRegister = async () => {
    if (!name || images.length < 5) {
      setMessage("Enter name and at least 5 images");
      return;
    }

    const formData = new FormData();
    images.forEach((img) => formData.append("files", img));
    formData.append("name", name);

    try {
      const res = await axios.post("http://127.0.0.1:8000/register", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setMessage(res.data.message);
      setName("");
      setImages([]);
    } catch (err: any) {
      setMessage(err.response?.data?.message || "Error registering");
    }
  };

  return (
    <div className="max-w-6xl mx-auto">
      <div className="bg-gray-800 rounded-lg p-6 mb-6">
        <h2 className="text-2xl font-bold mb-6">Register New Employee</h2>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Left side - Camera */}
          <div>
            {isCapturing && (
              <div className="mb-4 bg-black rounded-lg overflow-hidden">
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  className="w-full aspect-video object-cover"
                />
                <canvas ref={canvasRef} className="hidden" />
              </div>
            )}

            <div className="flex gap-4 mb-4">
              <button
                onClick={() => setIsCapturing(!isCapturing)}
                className={`flex-1 px-6 py-3 rounded-lg font-medium transition ${
                  isCapturing ? "bg-red-600 hover:bg-red-700" : "bg-blue-600 hover:bg-blue-700"
                }`}
              >
                {isCapturing ? "Stop Camera" : "Start Camera"}
              </button>

              {isCapturing && (
                <button
                  onClick={handleCapture}
                  className="px-8 py-3 bg-green-600 hover:bg-green-700 rounded-lg font-medium transition"
                >
                  Capture Photo
                </button>
              )}
            </div>

            <div className="p-4 bg-gray-700 rounded-lg">
              <p className="text-sm text-gray-300">
                Images collected: <span className="font-bold text-white">{images.length}</span> (minimum 5 required)
              </p>
              <div className="mt-2 flex gap-2 flex-wrap">
                {images.slice(0, 5).map((_, idx) => (
                  <div key={idx} className="w-12 h-12 bg-green-600 rounded flex items-center justify-center text-xs font-bold">
                    {idx + 1}
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Right side - Form */}
          <div className="flex flex-col justify-center">
            <div className="mb-4">
              <label className="block text-gray-400 text-sm mb-2">Employee Name</label>
              <input
                type="text"
                placeholder="Enter full name"
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="w-full px-4 py-3 bg-gray-700 rounded-lg text-white focus:outline-none focus:ring-2 focus:ring-purple-600"
              />
            </div>

            <div className="mb-4">
              <label className="block text-gray-400 text-sm mb-2">Or Upload Images</label>
              <input
                type="file"
                multiple
                accept="image/*"
                onChange={handleFileChange}
                className="w-full px-4 py-2 bg-gray-700 rounded-lg text-white file:mr-4 file:py-2 file:px-4 file:rounded file:border-0 file:bg-purple-600 file:text-white hover:file:bg-purple-700"
              />
            </div>

            <button
              onClick={handleRegister}
              disabled={!name || images.length < 5}
              className="w-full py-3 bg-purple-600 hover:bg-purple-700 rounded-lg font-medium transition disabled:opacity-50 disabled:cursor-not-allowed"
            >
              Register Employee
            </button>

            {message && (
              <div className={`mt-4 p-4 rounded-lg ${message.includes("successfully") ? "bg-green-900/30 text-green-400" : "bg-red-900/30 text-red-400"}`}>
                {message}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default Register;