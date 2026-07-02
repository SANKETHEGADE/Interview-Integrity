import React, { useState, useEffect, useRef, useCallback } from 'react';
import { GoogleGenAI } from "@google/genai";
import { 
  Mic, 
  MicOff, 
  Search, 
  AlertCircle, 
  CheckCircle2, 
  ShieldAlert, 
  History, 
  RefreshCw,
  Info,
  ExternalLink,
  Camera,
  CameraOff,
  Eye,
  EyeOff,
  User
} from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import ReactMarkdown from 'react-markdown';
import { cn } from './lib/utils';
import * as faceLandmarksDetection from '@tensorflow-models/face-landmarks-detection';
import '@tensorflow/tfjs-backend-webgl';

// Types
interface AnalysisResult {
  score: number; // 0-100, where 100 is high plagiarism
  summary: string;
  sources: { title: string; url: string }[];
  suspiciousPhrases: string[];
  aiProbability?: number; // 0-100
}

interface TranscriptSegment {
  id: string;
  text: string;
  timestamp: Date;
  isFinal: boolean;
}

interface GazeState {
  status: 'center' | 'left' | 'right' | 'up' | 'down' | 'unknown';
  isLookingAway: boolean;
  awayCount: number;
  incidentCount: number;
  calibration: {
    left: number;
    right: number;
    center: number;
    isDone: boolean;
  };
}

export default function App() {
  const [isRecording, setIsRecording] = useState(false);
  const [isCameraOn, setIsCameraOn] = useState(false);
  const [transcript, setTranscript] = useState<TranscriptSegment[]>([]);
  const [currentText, setCurrentText] = useState('');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  
  // Gaze Tracking State
  const [gaze, setGaze] = useState<GazeState>({ 
    status: 'unknown', 
    isLookingAway: false, 
    awayCount: 0, 
    incidentCount: 0,
    calibration: { left: -0.15, right: 0.15, center: 0, isDone: false }
  });
  const [isCalibrating, setIsCalibrating] = useState(false);
  const [calibrationStep, setCalibrationStep] = useState<'center' | 'left' | 'right' | 'done'>('done');
  const [isModelLoading, setIsModelLoading] = useState(false);

  const recognitionRef = useRef<any>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const detectorRef = useRef<faceLandmarksDetection.FaceLandmarksDetector | null>(null);
  const requestRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  // Check Permissions on Mount
  useEffect(() => {
    const checkPermissions = async () => {
      try {
        if (!navigator.permissions || !navigator.permissions.query) return;
        
        const cameraPermission = await navigator.permissions.query({ name: 'camera' as any });
        const micPermission = await navigator.permissions.query({ name: 'microphone' as any });
        
        const handlePermissionChange = () => {
          if (cameraPermission.state === 'denied' || micPermission.state === 'denied') {
            setError('Permissions were denied. Please enable them in your browser settings.');
          }
        };

        cameraPermission.onchange = handlePermissionChange;
        micPermission.onchange = handlePermissionChange;
      } catch (e) {
        console.log('Permissions API query not supported for camera/mic');
      }
    };
    checkPermissions();
  }, []);

  // Attach stream when camera is turned on and video element is ready
  useEffect(() => {
    if (isCameraOn && videoRef.current && streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
    }
  }, [isCameraOn]);

  // Initialize Speech Recognition
  useEffect(() => {
    const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (SpeechRecognition) {
      const recognition = new SpeechRecognition();
      recognition.continuous = true;
      recognition.interimResults = true;
      recognition.lang = 'en-US';

      recognition.onresult = (event: any) => {
        let interimTranscript = '';
        let finalTranscript = '';

        for (let i = event.resultIndex; i < event.results.length; ++i) {
          if (event.results[i].isFinal) {
            finalTranscript += event.results[i][0].transcript;
          } else {
            interimTranscript += event.results[i][0].transcript;
          }
        }

        if (finalTranscript) {
          setTranscript(prev => [
            ...prev,
            { id: Math.random().toString(36), text: finalTranscript, timestamp: new Date(), isFinal: true }
          ]);
          setCurrentText('');
        } else {
          setCurrentText(interimTranscript);
        }
      };

      recognition.onerror = (event: any) => {
        console.error('Speech recognition error', event.error);
        if (event.error === 'not-allowed' || event.error === 'permission-denied') {
          setError('Microphone access denied. Please enable it in your browser settings.');
        }
        setIsRecording(false);
      };

      recognition.onend = () => {
        if (isRecording) {
          try { recognition.start(); } catch (e) {}
        }
      };

      recognitionRef.current = recognition;
    } else {
      setError('Speech recognition is not supported in this browser.');
    }
  }, [isRecording]);

  // Load Face Detection Model
  useEffect(() => {
    const loadModel = async () => {
      setIsModelLoading(true);
      try {
        const model = faceLandmarksDetection.SupportedModels.MediaPipeFaceMesh;
        const detectorConfig: faceLandmarksDetection.MediaPipeFaceMeshTfjsModelConfig = {
          runtime: 'tfjs',
          refineLandmarks: true,
          maxFaces: 1
        };
        detectorRef.current = await faceLandmarksDetection.createDetector(model, detectorConfig);
      } catch (err) {
        console.error('Failed to load face detection model', err);
        setError('Failed to load eye tracking model.');
      } finally {
        setIsModelLoading(false);
      }
    };
    loadModel();
  }, []);

  // Camera and Gaze Tracking Loop
  const detectGaze = useCallback(async () => {
    if (!detectorRef.current || !videoRef.current || !isCameraOn || !canvasRef.current) return;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');

    if (video.readyState === 4 && ctx) {
      // Match canvas size to video
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }

      const faces = await detectorRef.current.estimateFaces(video);
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (faces.length > 0) {
        const face = faces[0];
        const keypoints = face.keypoints;

        // Draw Face Mesh (Subtle)
        ctx.fillStyle = 'rgba(99, 102, 241, 0.2)';
        keypoints.forEach(kp => {
          ctx.beginPath();
          ctx.arc(kp.x, kp.y, 1, 0, 2 * Math.PI);
          ctx.fill();
        });

        // Iris Landmarks (468-477)
        const leftIris = keypoints.filter(k => k.name === 'leftIris');
        const rightIris = keypoints.filter(k => k.name === 'rightIris');
        const leftEye = keypoints.filter(k => k.name === 'leftEye');
        const rightEye = keypoints.filter(k => k.name === 'rightEye');

        if (leftIris.length > 0 && rightIris.length > 0) {
          // Calculate Iris Centers
          const lIrisCenter = {
            x: leftIris.reduce((acc, k) => acc + k.x, 0) / leftIris.length,
            y: leftIris.reduce((acc, k) => acc + k.y, 0) / leftIris.length
          };
          const rIrisCenter = {
            x: rightIris.reduce((acc, k) => acc + k.x, 0) / rightIris.length,
            y: rightIris.reduce((acc, k) => acc + k.y, 0) / rightIris.length
          };

          // Draw Irises
          ctx.strokeStyle = '#6366f1';
          ctx.lineWidth = 2;
          [lIrisCenter, rIrisCenter].forEach(center => {
            ctx.beginPath();
            ctx.arc(center.x, center.y, 4, 0, 2 * Math.PI);
            ctx.stroke();
          });

          // Calculate Gaze Direction (Simplified Vector)
          const faceWidth = Math.abs(keypoints[454].x - keypoints[234].x);
          const noseTip = keypoints[1];
          const yaw = (noseTip.x - (keypoints[454].x + keypoints[234].x) / 2) / faceWidth;
          const pitch = (noseTip.y - (keypoints[10].y + keypoints[152].y) / 2) / faceWidth;

          // Calibration Logic
          if (isCalibrating) {
            if (calibrationStep === 'center') {
              setGaze(prev => ({ ...prev, calibration: { ...prev.calibration, center: yaw } }));
            } else if (calibrationStep === 'left') {
              setGaze(prev => ({ ...prev, calibration: { ...prev.calibration, left: yaw } }));
            } else if (calibrationStep === 'right') {
              setGaze(prev => ({ ...prev, calibration: { ...prev.calibration, right: yaw } }));
            }
          }

          // Draw Gaze Lines
          ctx.strokeStyle = 'rgba(244, 63, 94, 0.8)';
          ctx.lineWidth = 3;
          [lIrisCenter, rIrisCenter].forEach(center => {
            ctx.beginPath();
            ctx.moveTo(center.x, center.y);
            // Project line forward based on yaw/pitch
            const lineLength = 100;
            const targetX = center.x - yaw * lineLength * 5; // Inverted because of mirror
            const targetY = center.y + pitch * lineLength * 2;
            ctx.lineTo(targetX, targetY);
            ctx.stroke();
            
            // Draw arrowhead
            ctx.beginPath();
            ctx.arc(targetX, targetY, 3, 0, 2 * Math.PI);
            ctx.fillStyle = '#f43f5e';
            ctx.fill();
          });

          // Normalized Gaze Detection based on calibration
          const normalizedYaw = yaw - gaze.calibration.center;
          const leftThreshold = (gaze.calibration.left - gaze.calibration.center) * 0.7;
          const rightThreshold = (gaze.calibration.right - gaze.calibration.center) * 0.7;
          
          // Pitch thresholds (standardized as we don't calibrate vertical yet)
          const upThreshold = -0.08;
          const downThreshold = 0.08;

          let status: GazeState['status'] = 'center';
          let isAway = false;

          if (normalizedYaw > Math.abs(rightThreshold)) status = 'right';
          else if (normalizedYaw < -Math.abs(leftThreshold)) status = 'left';
          else if (pitch < upThreshold) status = 'up';
          else if (pitch > downThreshold) status = 'down';
          
          if (status !== 'center' && !isCalibrating) isAway = true;

          setGaze(prev => {
            const wasLookingAway = prev.isLookingAway;
            const isNowLookingAway = isAway;
            const newIncidentCount = (!wasLookingAway && isNowLookingAway) ? prev.incidentCount + 1 : prev.incidentCount;
            
            return {
              ...prev,
              status,
              isLookingAway: isAway,
              awayCount: isAway ? prev.awayCount + 1 : prev.awayCount,
              incidentCount: newIncidentCount
            };
          });
        }
      } else {
        setGaze(prev => ({ ...prev, status: 'unknown', isLookingAway: true }));
      }
    }
    requestRef.current = requestAnimationFrame(detectGaze);
  }, [isCameraOn]);

  useEffect(() => {
    if (isCameraOn) {
      detectGaze();
    } else {
      if (requestRef.current) cancelAnimationFrame(requestRef.current);
    }
    return () => {
      if (requestRef.current) cancelAnimationFrame(requestRef.current);
    };
  }, [isCameraOn, detectGaze]);

  const startCalibration = () => {
    setIsCalibrating(true);
    setCalibrationStep('center');
    
    // Sequence: Center (2s) -> Left (2s) -> Right (2s) -> Done
    setTimeout(() => setCalibrationStep('left'), 2500);
    setTimeout(() => setCalibrationStep('right'), 5000);
    setTimeout(() => {
      setCalibrationStep('done');
      setIsCalibrating(false);
      setGaze(prev => ({ ...prev, calibration: { ...prev.calibration, isDone: true } }));
    }, 7500);
  };

  const toggleCamera = async () => {
    if (isCameraOn) {
      const stream = streamRef.current;
      stream?.getTracks().forEach(track => track.stop());
      streamRef.current = null;
      setIsCameraOn(false);
      setIsCalibrating(false);
      setCalibrationStep('done');
      setGaze(prev => ({ ...prev, status: 'unknown', isLookingAway: false }));
    } else {
      setError(null);
      try {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          throw new Error('Camera access is not supported in this browser.');
        }
        const stream = await navigator.mediaDevices.getUserMedia({ 
          video: { 
            width: { ideal: 640 }, 
            height: { ideal: 480 },
            facingMode: 'user'
          } 
        });
        streamRef.current = stream;
        setIsCameraOn(true);
        
        // Start calibration if not done
        if (!gaze.calibration.isDone) {
          startCalibration();
        }
      } catch (err: any) {
        console.error('Camera access error:', err);
        if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
          setError('Camera access denied. Please click the lock icon in your address bar and set Camera to "Allow".');
        } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
          setError('No camera found on this device.');
        } else {
          setError(`Camera error: ${err.message || 'Unknown error'}`);
        }
      }
    }
  };

  // Auto-scroll transcript
  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [transcript, currentText]);

  const toggleRecording = () => {
    if (isRecording) {
      recognitionRef.current?.stop();
      setIsRecording(false);
    } else {
      setError(null);
      try {
        recognitionRef.current?.start();
        setIsRecording(true);
      } catch (e) {
        console.error('Failed to start recognition', e);
      }
    }
  };

  const clearTranscript = () => {
    setTranscript([]);
    setCurrentText('');
    setAnalysis(null);
    setGaze(prev => ({ ...prev, awayCount: 0, incidentCount: 0 }));
  };

  const analyzePlagiarism = async () => {
    const fullText = transcript.map(t => t.text).join(' ') + ' ' + currentText;
    if (fullText.trim().length < 20) {
      setError('Please provide more speech for a meaningful analysis.');
      return;
    }

    setIsAnalyzing(true);
    setError(null);

    try {
      const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY! });
      const response = await ai.models.generateContent({
        model: "gemini-3-flash-preview",
        contents: [
          {
            role: "user",
            parts: [{
              text: `Analyze the following interview transcript for potential plagiarism, "scripted" answers, or AI-generated content. 
              
              Context:
              - Transcript: "${fullText}"
              - Gaze Tracking: The candidate looked away from the screen approximately ${gaze.awayCount} times during the session.
              
              Check for:
              1. Direct matches with common interview answer banks or online sources.
              2. Typical AI linguistic patterns (overly structured, perfect grammar, generic).
              3. "Scripted" feel: answers that sound like they are being read.
              4. Gaze Correlation: If the candidate looked away frequently, does it correlate with more "scripted" or "AI-like" segments?
              
              Provide a JSON response with:
              - score: 0-100 (100 being highly likely plagiarized, scripted, or AI-generated)
              - summary: A detailed explanation of the findings, including thoughts on the gaze behavior.
              - sources: Array of {title, url} if matches are found.
              - suspiciousPhrases: Array of strings that seem copied, overly formal, or AI-generated.
              - aiProbability: 0-100 (probability that this was generated by an AI model).`
            }]
          }
        ],
        config: {
          tools: [{ googleSearch: {} }],
          responseMimeType: "application/json"
        }
      });

      const result = JSON.parse(response.text);
      
      const groundingChunks = response.candidates?.[0]?.groundingMetadata?.groundingChunks;
      const searchSources = groundingChunks?.map((chunk: any) => ({
        title: chunk.web?.title || 'Source',
        url: chunk.web?.uri || '#'
      })) || [];

      setAnalysis({
        ...result,
        sources: [...(result.sources || []), ...searchSources].filter((v, i, a) => a.findIndex(t => t.url === v.url) === i)
      });
    } catch (err) {
      console.error('Analysis error:', err);
      setError('Failed to analyze transcript. Please try again.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const getScoreColor = (score: number) => {
    if (score < 30) return 'text-emerald-500';
    if (score < 60) return 'text-amber-500';
    return 'text-rose-500';
  };

  const getScoreBg = (score: number) => {
    if (score < 30) return 'bg-emerald-50';
    if (score < 60) return 'bg-amber-50';
    return 'bg-rose-50';
  };

  const getGazeExplanation = (status: GazeState['status']) => {
    switch (status) {
      case 'center': return "Maintaining direct eye contact with the interviewer/screen.";
      case 'left': return "Looking towards the left side. May indicate reading side notes.";
      case 'right': return "Looking towards the right side. May indicate checking external resources.";
      case 'up': return "Looking upwards. Often associated with deep thinking or distraction.";
      case 'down': return "Looking downwards. Could indicate reading from a phone or physical paper.";
      default: return "Positioning detected. Calibrating focus...";
    }
  };

  return (
    <div className="min-h-screen bg-[#F8F9FA] text-[#1A1A1A] font-sans selection:bg-indigo-100">
      {/* Header */}
      <header className="border-b border-gray-200 bg-white sticky top-0 z-10">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 bg-indigo-600 rounded-xl flex items-center justify-center text-white">
              <ShieldAlert size={24} />
            </div>
            <div>
              <h1 className="font-bold text-lg tracking-tight">Interview Integrity AI</h1>
              <p className="text-xs text-gray-500 font-medium uppercase tracking-wider">Plagiarism, AI & Gaze Detection</p>
            </div>
          </div>
          
          <div className="flex items-center gap-4">
            {isRecording && (
              <motion.div 
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                className="flex items-center gap-2 px-3 py-1 bg-rose-50 text-rose-600 rounded-full text-xs font-bold uppercase tracking-widest"
              >
                <div className="w-2 h-2 bg-rose-600 rounded-full animate-pulse" />
                Live Audio
              </motion.div>
            )}
            {isCameraOn && (
              <motion.div 
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                className="flex items-center gap-2 px-3 py-1 bg-indigo-50 text-indigo-600 rounded-full text-xs font-bold uppercase tracking-widest"
              >
                <div className="w-2 h-2 bg-indigo-600 rounded-full animate-pulse" />
                Gaze Tracking
              </motion.div>
            )}
            <button 
              onClick={clearTranscript}
              className="p-2 text-gray-400 hover:text-gray-600 transition-colors"
              title="Clear all"
            >
              <RefreshCw size={20} />
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-6 py-8 grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Left Column: Transcript & Camera */}
        <div className="lg:col-span-7 space-y-6">
          {/* Camera Feed */}
          <div className="bg-black rounded-2xl border border-gray-200 shadow-sm overflow-hidden relative aspect-video bg-gray-900 group">
            {!isCameraOn ? (
              <div className="absolute inset-0 flex flex-col items-center justify-center text-gray-500 space-y-4 z-20">
                <div className="w-16 h-16 rounded-full bg-gray-800 flex items-center justify-center">
                  <CameraOff size={32} />
                </div>
                <p className="text-sm font-medium">Camera is turned off</p>
                <button 
                  onClick={toggleCamera}
                  className="px-6 py-2 bg-indigo-600 text-white rounded-lg font-bold hover:bg-indigo-700 transition-colors"
                >
                  Enable Camera
                </button>
              </div>
            ) : (
              <div className="relative w-full h-full rounded-2xl overflow-hidden shadow-inner">
                <video 
                  ref={videoRef}
                  autoPlay 
                  muted 
                  playsInline 
                  className="absolute inset-0 w-full h-full object-cover rounded-2xl"
                  style={{ transform: 'scaleX(-1)' }}
                />
                <canvas 
                  ref={canvasRef}
                  className="absolute inset-0 w-full h-full object-cover pointer-events-none z-10 rounded-2xl"
                  style={{ transform: 'scaleX(-1)' }}
                />
                <div className="absolute top-4 left-4 flex flex-col gap-2 z-30">
                  <div className={cn(
                    "px-3 py-1.5 rounded-lg text-[10px] font-bold uppercase tracking-widest flex items-center gap-2 backdrop-blur-md",
                    gaze.isLookingAway ? "bg-rose-500/80 text-white" : "bg-emerald-500/80 text-white"
                  )}>
                    {gaze.isLookingAway ? <EyeOff size={14} /> : <Eye size={14} />}
                    {gaze.isLookingAway ? `Looking ${gaze.status}` : "Looking at Screen"}
                  </div>
                  
                  {/* Gaze Explanation Tooltip */}
                  <motion.div 
                    initial={{ opacity: 0, x: -10 }}
                    animate={{ opacity: 1, x: 0 }}
                    key={gaze.status}
                    className="max-w-[180px] px-3 py-2 bg-black/60 backdrop-blur-md rounded-xl text-[10px] text-white/90 leading-tight border border-white/10"
                  >
                    <p className="font-bold text-indigo-300 mb-1 uppercase tracking-tighter">Behavior Insight:</p>
                    {getGazeExplanation(gaze.status)}
                  </motion.div>

                  <div className="flex gap-2">
                    <div className="px-3 py-1.5 rounded-lg text-[10px] font-bold uppercase tracking-widest bg-black/40 text-white backdrop-blur-md flex items-center gap-2">
                      <AlertCircle size={14} />
                      Away Count: {gaze.incidentCount}
                    </div>
                    <div className="px-3 py-1.5 rounded-lg text-[10px] font-bold uppercase tracking-widest bg-black/40 text-white backdrop-blur-md flex items-center gap-2">
                      <History size={14} />
                      Total Time: {Math.floor(gaze.awayCount / 30)}s
                    </div>
                  </div>
                </div>
                <button 
                  onClick={toggleCamera}
                  className="absolute bottom-4 right-4 p-3 bg-white/10 hover:bg-white/20 text-white rounded-full backdrop-blur-md transition-all z-30"
                >
                  <CameraOff size={20} />
                </button>

                {/* Calibration Overlay */}
                <AnimatePresence>
                  {isCalibrating && (
                    <motion.div 
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      exit={{ opacity: 0 }}
                      className="absolute inset-0 z-50 flex items-center justify-center bg-black/40 backdrop-blur-sm rounded-2xl"
                    >
                      <div className="text-center space-y-6 max-w-xs p-8 bg-white rounded-3xl shadow-2xl">
                        <div className="flex justify-center">
                          <div className="w-12 h-12 bg-indigo-100 text-indigo-600 rounded-full flex items-center justify-center animate-bounce">
                            <Eye size={24} />
                          </div>
                        </div>
                        <div className="space-y-2">
                          <h3 className="text-lg font-bold text-gray-900">Calibrating...</h3>
                          <p className="text-sm text-gray-500">
                            {calibrationStep === 'center' && "Please look directly at the center of the screen."}
                            {calibrationStep === 'left' && "Now, look at the far left edge of the screen."}
                            {calibrationStep === 'right' && "Finally, look at the far right edge of the screen."}
                          </p>
                        </div>
                        <div className="flex justify-center gap-2">
                          <div className={cn("w-2 h-2 rounded-full transition-colors", calibrationStep === 'center' ? "bg-indigo-600 w-6" : "bg-gray-200")} />
                          <div className={cn("w-2 h-2 rounded-full transition-colors", calibrationStep === 'left' ? "bg-indigo-600 w-6" : "bg-gray-200")} />
                          <div className={cn("w-2 h-2 rounded-full transition-colors", calibrationStep === 'right' ? "bg-indigo-600 w-6" : "bg-gray-200")} />
                        </div>
                      </div>

                      {/* Calibration Points */}
                      {calibrationStep === 'center' && (
                        <motion.div 
                          initial={{ scale: 0 }} animate={{ scale: 1 }}
                          className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-8 h-8 border-4 border-indigo-600 rounded-full flex items-center justify-center"
                        >
                          <div className="w-2 h-2 bg-indigo-600 rounded-full" />
                        </motion.div>
                      )}
                      {calibrationStep === 'left' && (
                        <motion.div 
                          initial={{ scale: 0 }} animate={{ scale: 1 }}
                          className="absolute top-1/2 left-8 -translate-y-1/2 w-8 h-8 border-4 border-indigo-600 rounded-full flex items-center justify-center"
                        >
                          <div className="w-2 h-2 bg-indigo-600 rounded-full" />
                        </motion.div>
                      )}
                      {calibrationStep === 'right' && (
                        <motion.div 
                          initial={{ scale: 0 }} animate={{ scale: 1 }}
                          className="absolute top-1/2 right-8 -translate-y-1/2 w-8 h-8 border-4 border-indigo-600 rounded-full flex items-center justify-center"
                        >
                          <div className="w-2 h-2 bg-indigo-600 rounded-full" />
                        </motion.div>
                      )}
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            )}
            {isModelLoading && (
              <div className="absolute inset-0 bg-black/60 flex flex-col items-center justify-center text-white space-y-4 z-40">
                <RefreshCw size={32} className="animate-spin text-indigo-400" />
                <p className="text-sm font-medium">Loading AI Vision Model...</p>
              </div>
            )}
          </div>

          {/* Transcript */}
          <div className="bg-white rounded-2xl border border-gray-200 shadow-sm overflow-hidden flex flex-col h-[400px]">
            <div className="px-6 py-4 border-b border-gray-100 flex items-center justify-between bg-gray-50/50">
              <div className="flex items-center gap-2 text-sm font-semibold text-gray-700">
                <History size={18} className="text-gray-400" />
                Interview Transcript
              </div>
              <span className="text-xs text-gray-400 font-mono">
                {transcript.length} segments
              </span>
            </div>

            <div 
              ref={scrollRef}
              className="flex-1 overflow-y-auto p-6 space-y-4 scroll-smooth"
            >
              {transcript.length === 0 && !currentText && (
                <div className="h-full flex flex-col items-center justify-center text-center space-y-4 opacity-40">
                  <div className="w-16 h-16 rounded-full bg-gray-100 flex items-center justify-center">
                    <Mic size={32} />
                  </div>
                  <p className="text-sm max-w-[200px]">
                    Start recording to capture the interview speech in real-time.
                  </p>
                </div>
              )}

              {transcript.map((segment) => (
                <motion.div 
                  key={segment.id}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="group relative"
                >
                  <div className="flex items-start gap-4">
                    <div className="text-[10px] font-mono text-gray-400 mt-1.5 w-12 shrink-0">
                      {segment.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}
                    </div>
                    <div className="bg-gray-50 rounded-2xl px-4 py-3 text-[15px] leading-relaxed text-gray-800 group-hover:bg-gray-100 transition-colors">
                      {segment.text}
                    </div>
                  </div>
                </motion.div>
              ))}

              {currentText && (
                <div className="flex items-start gap-4 animate-pulse">
                  <div className="text-[10px] font-mono text-gray-400 mt-1.5 w-12 shrink-0">
                    NOW
                  </div>
                  <div className="bg-indigo-50/50 border border-indigo-100 rounded-2xl px-4 py-3 text-[15px] leading-relaxed text-indigo-900/70 italic">
                    {currentText}...
                  </div>
                </div>
              )}
            </div>

            <div className="p-6 border-t border-gray-100 bg-gray-50/30 flex items-center gap-4">
              <button
                onClick={toggleRecording}
                className={cn(
                  "flex-1 flex items-center justify-center gap-2 py-4 rounded-xl font-bold transition-all active:scale-[0.98]",
                  isRecording 
                    ? "bg-rose-600 text-white shadow-lg shadow-rose-200 hover:bg-rose-700" 
                    : "bg-indigo-600 text-white shadow-lg shadow-indigo-200 hover:bg-indigo-700"
                )}
              >
                {isRecording ? <MicOff size={20} /> : <Mic size={20} />}
                {isRecording ? "Stop Recording" : "Start Live Transcription"}
              </button>
              
              <button
                onClick={analyzePlagiarism}
                disabled={isAnalyzing || (transcript.length === 0 && !currentText)}
                className="px-6 py-4 bg-white border border-gray-200 rounded-xl font-bold text-gray-700 hover:bg-gray-50 disabled:opacity-50 disabled:cursor-not-allowed transition-all flex items-center gap-2"
              >
                {isAnalyzing ? <RefreshCw size={20} className="animate-spin" /> : <Search size={20} />}
                Analyze
              </button>
            </div>
          </div>

          {error && (
            <motion.div 
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              className="bg-rose-50 border border-rose-100 p-4 rounded-xl space-y-3"
            >
              <div className="flex items-start gap-3 text-rose-700 text-sm">
                <AlertCircle size={18} className="shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <p className="font-bold">Access Error</p>
                  <p>{error}</p>
                </div>
              </div>
              
              {error.includes('denied') && (
                <div className="bg-white/50 rounded-lg p-3 text-[11px] text-rose-600 space-y-2 border border-rose-100">
                  <p className="font-bold uppercase tracking-wider">How to fix:</p>
                  <ol className="list-decimal list-inside space-y-1">
                    <li>Click the <b>lock icon</b> (🔒) or <b>settings icon</b> in your browser's address bar.</li>
                    <li>Ensure <b>Camera</b> and <b>Microphone</b> are set to <b>"Allow"</b>.</li>
                    <li>Refresh this page to apply the changes.</li>
                    <li>If you are in a private/incognito window, some permissions might be blocked by default.</li>
                  </ol>
                </div>
              )}
            </motion.div>
          )}
        </div>

        {/* Right Column: Analysis */}
        <div className="lg:col-span-5 space-y-6">
          <div className="bg-white rounded-2xl border border-gray-200 shadow-sm overflow-hidden flex flex-col h-full min-h-[600px]">
            <div className="px-6 py-4 border-b border-gray-100 bg-gray-50/50 flex items-center gap-2 text-sm font-semibold text-gray-700">
              <CheckCircle2 size={18} className="text-indigo-500" />
              Integrity Analysis
            </div>

            <div className="flex-1 p-6 overflow-y-auto">
              <AnimatePresence mode="wait">
                {!analysis && !isAnalyzing && (
                  <motion.div 
                    key="empty"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                    className="h-full flex flex-col items-center justify-center text-center space-y-4 opacity-40 py-20"
                  >
                    <div className="w-16 h-16 rounded-full bg-gray-100 flex items-center justify-center">
                      <Search size={32} />
                    </div>
                    <div className="space-y-1">
                      <p className="font-bold text-gray-900">No Analysis Yet</p>
                      <p className="text-sm max-w-[240px]">
                        Speak for at least 20 characters and click "Analyze" to check for plagiarism.
                      </p>
                    </div>
                  </motion.div>
                )}

                {isAnalyzing && (
                  <motion.div 
                    key="loading"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                    className="h-full flex flex-col items-center justify-center py-20 space-y-6"
                  >
                    <div className="relative">
                      <div className="w-20 h-20 border-4 border-indigo-100 rounded-full" />
                      <div className="w-20 h-20 border-4 border-indigo-600 border-t-transparent rounded-full animate-spin absolute top-0" />
                    </div>
                    <div className="text-center space-y-2">
                      <p className="font-bold text-gray-900">Scanning the Web...</p>
                      <p className="text-sm text-gray-500">Gemini is analyzing speech patterns, sources, and gaze behavior.</p>
                    </div>
                  </motion.div>
                )}

                {analysis && !isAnalyzing && (
                  <motion.div 
                    key="result"
                    initial={{ opacity: 0, scale: 0.95 }}
                    animate={{ opacity: 1, scale: 1 }}
                    className="space-y-8"
                  >
                    {/* Score Circle */}
                    <div className="flex flex-col items-center justify-center space-y-4">
                      <div className="flex gap-8 items-center">
                        <div className={cn(
                          "w-32 h-32 rounded-full flex flex-col items-center justify-center border-8 transition-colors duration-500",
                          analysis.score < 30 ? "border-emerald-100" : analysis.score < 60 ? "border-amber-100" : "border-rose-100"
                        )}>
                          <span className={cn("text-4xl font-black", getScoreColor(analysis.score))}>
                            {analysis.score}%
                          </span>
                          <span className="text-[10px] font-bold uppercase tracking-widest text-gray-400">Integrity</span>
                        </div>

                        {analysis.aiProbability !== undefined && (
                          <div className={cn(
                            "w-32 h-32 rounded-full flex flex-col items-center justify-center border-8 transition-colors duration-500",
                            analysis.aiProbability < 30 ? "border-emerald-100" : analysis.aiProbability < 60 ? "border-amber-100" : "border-rose-100"
                          )}>
                            <span className={cn("text-4xl font-black", getScoreColor(analysis.aiProbability))}>
                              {analysis.aiProbability}%
                            </span>
                            <span className="text-[10px] font-bold uppercase tracking-widest text-gray-400">AI Prob.</span>
                          </div>
                        )}
                      </div>
                      
                      <div className={cn(
                        "px-4 py-1.5 rounded-full text-xs font-bold uppercase tracking-wider",
                        getScoreBg(analysis.score),
                        getScoreColor(analysis.score)
                      )}>
                        {analysis.score < 30 ? "High Integrity" : analysis.score < 60 ? "Moderate Risk" : "High Risk Detected"}
                      </div>
                    </div>

                    {/* Summary */}
                    <div className="space-y-3">
                      <h3 className="text-xs font-bold uppercase tracking-widest text-gray-400 flex items-center gap-2">
                        <Info size={14} />
                        Analysis Summary
                      </h3>
                      <div className="prose prose-sm text-gray-600 leading-relaxed">
                        <ReactMarkdown>{analysis.summary}</ReactMarkdown>
                      </div>
                    </div>

                    {/* Suspicious Phrases */}
                    {analysis.suspiciousPhrases && analysis.suspiciousPhrases.length > 0 && (
                      <div className="space-y-3">
                        <h3 className="text-xs font-bold uppercase tracking-widest text-gray-400 flex items-center gap-2">
                          <AlertCircle size={14} />
                          Suspicious Segments
                        </h3>
                        <div className="flex flex-wrap gap-2">
                          {analysis.suspiciousPhrases.map((phrase, i) => (
                            <span key={i} className="px-3 py-1.5 bg-rose-50 text-rose-700 text-xs font-medium rounded-lg border border-rose-100">
                              "{phrase}"
                            </span>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Sources */}
                    {analysis.sources && analysis.sources.length > 0 && (
                      <div className="space-y-3">
                        <h3 className="text-xs font-bold uppercase tracking-widest text-gray-400 flex items-center gap-2">
                          <Search size={14} />
                          Potential Sources
                        </h3>
                        <div className="space-y-2">
                          {analysis.sources.map((source, i) => (
                            <a 
                              key={i} 
                              href={source.url} 
                              target="_blank" 
                              rel="noopener noreferrer"
                              className="flex items-center justify-between p-3 bg-gray-50 border border-gray-100 rounded-xl hover:bg-gray-100 transition-colors group"
                            >
                              <div className="flex flex-col overflow-hidden">
                                <span className="text-sm font-bold text-gray-800 truncate">{source.title}</span>
                                <span className="text-[10px] text-gray-400 truncate">{source.url}</span>
                              </div>
                              <ExternalLink size={14} className="text-gray-300 group-hover:text-indigo-500 transition-colors shrink-0" />
                            </a>
                          ))}
                        </div>
                      </div>
                    )}
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </div>
        </div>
      </main>

      {/* Footer Info */}
      <footer className="max-w-7xl mx-auto px-6 py-12 border-t border-gray-200">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-8 text-sm text-gray-500">
          <div className="space-y-2">
            <h4 className="font-bold text-gray-900">How it works</h4>
            <p>We use the Web Speech API for real-time transcription and Gemini 3 Flash with Google Search grounding to detect scripted answers, AI-generated content, and suspicious gaze patterns.</p>
          </div>
          <div className="space-y-2">
            <h4 className="font-bold text-gray-900">Privacy</h4>
            <p>Audio and video are processed locally in your browser. Only the text transcript and gaze statistics are sent to Gemini for analysis.</p>
          </div>
          <div className="space-y-2">
            <h4 className="font-bold text-gray-900">Limitations</h4>
            <p>Gaze tracking depends on lighting and camera quality. Use as a supporting tool for integrity verification.</p>
          </div>
        </div>
      </footer>
    </div>
  );
}
