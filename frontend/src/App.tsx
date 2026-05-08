import React, { useState, useRef } from 'react';
import { UploadCloud, FileImage, CheckCircle, AlertCircle, Download, ShieldAlert, Cpu, FileSearch, Loader2 } from 'lucide-react';

type AppState = 'upload' | 'loading' | 'results';

interface ResultData {
  pipeline: number;
  sha256: string;
  verdict: string;
  confidence: number;
  class_scores?: Record<string, number>;
  heatmap_base64?: string;
  pgd_available?: boolean;
}

function App() {
  const [appState, setAppState] = useState<AppState>('upload');
  const [file, setFile] = useState<File | null>(null);
  const [pipeline, setPipeline] = useState<string>('2');
  const [taskId, setTaskId] = useState<string>('');
  const [result, setResult] = useState<ResultData | null>(null);
  const [errorMsg, setErrorMsg] = useState<string>('');

  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const droppedFile = e.dataTransfer.files[0];
      if (['image/jpeg', 'image/png', 'image/webp'].includes(droppedFile.type)) {
        setFile(droppedFile);
      } else {
        alert('Only JPG, PNG, and WebP images are supported.');
      }
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      setFile(e.target.files[0]);
    }
  };

  const pollStatus = async (id: string) => {
    try {
      const res = await fetch(`/api/status/${id}`);
      const data = await res.json();
      
      if (data.status === 'completed') {
        const resultRes = await fetch(`/api/result/${id}`);
        const resultData = await resultRes.json();
        setResult(resultData);
        setAppState('results');
      } else if (data.status === 'failed') {
        setErrorMsg('Analysis failed processing.');
        setAppState('upload');
      } else {
        setTimeout(() => pollStatus(id), 2000);
      }
    } catch (err) {
      setErrorMsg('Error polling status.');
      setAppState('upload');
    }
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setAppState('loading');
    setErrorMsg('');
    
    const formData = new FormData();
    formData.append('file', file);
    formData.append('pipeline', pipeline);

    try {
      const res = await fetch('/api/analyze', {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) throw new Error('Analysis request failed');
      const data = await res.json();
      setTaskId(data.task_id);
      pollStatus(data.task_id);
    } catch (err) {
      setErrorMsg('Failed to connect to the backend.');
      setAppState('upload');
    }
  };

  const handleDownloadReport = () => {
    if (taskId) {
      window.open(`/api/report/${taskId}`, '_blank');
    }
  };

  const resetApp = () => {
    setAppState('upload');
    setFile(null);
    setTaskId('');
    setResult(null);
    setErrorMsg('');
  };

  const isReal = result?.verdict.toUpperCase() === 'REAL';
  const verdictColor = isReal ? 'text-dark-success border-dark-success' : 'text-dark-danger border-dark-danger';
  const gaugeColor = isReal ? 'bg-dark-success' : 'bg-dark-danger';

  return (
    <div className="flex min-h-screen bg-dark-bg text-dark-text font-sans">
      
      {/* Sidebar */}
      <aside className="w-64 bg-dark-card border-r border-dark-border flex flex-col items-center py-8">
        <ShieldAlert className="w-12 h-12 text-dark-accent mb-4" />
        <h1 className="text-2xl font-bold tracking-tight text-white mb-1">Let's Unmask</h1>
        <p className="text-sm text-dark-textMuted text-center px-4 mb-10">Advanced Forensic Media Analysis</p>
        
        <nav className="w-full flex flex-col gap-2 px-4">
          <button onClick={resetApp} className="w-full flex items-center gap-3 px-4 py-3 rounded-lg bg-dark-bg text-dark-accent font-medium border border-dark-border hover:bg-dark-border transition-colors">
            <FileSearch className="w-5 h-5" />
            New Analysis
          </button>
        </nav>
      </aside>

      {/* Main Content */}
      <main className="flex-1 flex flex-col overflow-y-auto">
        <header className="h-16 border-b border-dark-border flex items-center px-8 bg-dark-bg/80 backdrop-blur-md sticky top-0 z-10">
          <h2 className="text-xl font-semibold text-white">Dashboard</h2>
        </header>

        <div className="p-8 max-w-4xl mx-auto w-full flex-1">
          {appState === 'upload' && (
            <div className="space-y-6 animate-in fade-in zoom-in duration-500">
              {errorMsg && (
                <div className="bg-dark-danger/10 border border-dark-danger text-dark-danger p-4 rounded-lg flex items-center gap-3">
                  <AlertCircle className="w-5 h-5 flex-shrink-0" />
                  <p>{errorMsg}</p>
                </div>
              )}
              
              <div className="card">
                <h3 className="text-lg font-semibold text-white mb-4">1. Select Pipeline</h3>
                <div className="grid sm:grid-cols-2 gap-4">
                  <div 
                    className={`cursor-pointer rounded-xl p-4 border-2 transition-all ${pipeline === '1' ? 'border-dark-accent bg-dark-accent/10' : 'border-dark-border bg-dark-bg hover:border-dark-textMuted'}`}
                    onClick={() => setPipeline('1')}
                  >
                    <div className="flex items-center gap-3 mb-2">
                      <Cpu className={`w-6 h-6 ${pipeline === '1' ? 'text-dark-accent' : 'text-dark-textMuted'}`} />
                      <h4 className="font-semibold text-white">AI Generation Check</h4>
                    </div>
                    <p className="text-sm text-dark-textMuted">Detects Midjourney, DALL-E, Stable Diffusion, etc. using Dual Models.</p>
                  </div>

                  <div 
                    className={`cursor-pointer rounded-xl p-4 border-2 transition-all ${pipeline === '2' ? 'border-dark-accent bg-dark-accent/10' : 'border-dark-border bg-dark-bg hover:border-dark-textMuted'}`}
                    onClick={() => setPipeline('2')}
                  >
                    <div className="flex items-center gap-3 mb-2">
                      <ShieldAlert className={`w-6 h-6 ${pipeline === '2' ? 'text-dark-accent' : 'text-dark-textMuted'}`} />
                      <h4 className="font-semibold text-white">Deepfake Face Check</h4>
                    </div>
                    <p className="text-sm text-dark-textMuted">Detects face swaps and reenactments with Grad-CAM Forensic Heatmaps.</p>
                  </div>
                </div>
              </div>

              <div className="card">
                <h3 className="text-lg font-semibold text-white mb-4">2. Upload Evidence</h3>
                <div 
                  className="border-2 border-dashed border-dark-border hover:border-dark-accent bg-dark-bg transition-colors flex flex-col items-center justify-center py-20 rounded-xl cursor-pointer"
                  onDragOver={handleDragOver}
                  onDrop={handleDrop}
                  onClick={() => fileInputRef.current?.click()}
                >
                  <input 
                    type="file" 
                    ref={fileInputRef} 
                    onChange={handleFileChange} 
                    accept="image/jpeg, image/png, image/webp" 
                    className="hidden" 
                  />
                  {file ? (
                    <div className="flex flex-col items-center">
                      <div className="w-16 h-16 rounded-full bg-dark-accent/20 flex items-center justify-center text-dark-accent mb-4">
                        <FileImage className="w-8 h-8" />
                      </div>
                      <p className="font-semibold text-lg text-white">{file.name}</p>
                      <p className="text-dark-textMuted text-sm">{(file.size / 1024 / 1024).toFixed(2)} MB</p>
                    </div>
                  ) : (
                    <div className="flex flex-col items-center">
                      <div className="w-16 h-16 rounded-full bg-dark-border flex items-center justify-center text-dark-textMuted mb-4">
                        <UploadCloud className="w-8 h-8" />
                      </div>
                      <p className="font-semibold text-lg text-white">Drag & drop your image here</p>
                      <p className="text-dark-textMuted text-sm mt-1">Supports JPG, PNG, WebP</p>
                    </div>
                  )}
                </div>
              </div>

              <div className="flex justify-end">
                <button 
                  onClick={handleAnalyze} 
                  disabled={!file}
                  className={`btn-primary w-full sm:w-auto text-lg px-8 py-3 flex items-center justify-center gap-2 ${!file ? 'opacity-50 cursor-not-allowed' : ''}`}
                >
                  <ShieldAlert className="w-5 h-5" />
                  Run Analysis
                </button>
              </div>
            </div>
          )}

          {appState === 'loading' && (
            <div className="flex flex-col items-center justify-center py-40 space-y-6 animate-in fade-in duration-500">
              <Loader2 className="w-16 h-16 text-dark-accent animate-spin" />
              <h2 className="text-2xl font-semibold text-white">Analyzing Media Artifact...</h2>
              <p className="text-dark-textMuted">Performing forensic extraction and deep neural inspection.</p>
            </div>
          )}

          {appState === 'results' && result && (
            <div className="space-y-6 animate-in slide-in-from-bottom-4 duration-500">
              
              <div className="grid md:grid-cols-3 gap-6">
                {/* Verdict Badge */}
                <div className={`md:col-span-2 card border-l-4 ${isReal ? 'border-l-dark-success' : 'border-l-dark-danger'} flex flex-col justify-center`}>
                  <h3 className="text-sm font-semibold text-dark-textMuted uppercase tracking-wider mb-2">Final Verdict</h3>
                  <div className="flex items-center gap-6">
                    <h2 className={`text-4xl font-bold uppercase tracking-wide ${verdictColor}`}>{result.verdict}</h2>
                  </div>
                  <div className="mt-6">
                    <div className="flex justify-between text-sm font-medium text-dark-textMuted mb-2">
                      <span>Confidence Score</span>
                      <span>{(result.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <div className="w-full h-3 bg-dark-bg rounded-full overflow-hidden border border-dark-border">
                      <div 
                        className={`h-full ${gaugeColor} transition-all duration-1000 ease-out`} 
                        style={{ width: `${result.confidence * 100}%` }}
                      ></div>
                    </div>
                  </div>
                </div>

                {/* File Details */}
                <div className="card flex flex-col justify-center">
                  <h3 className="text-sm font-semibold text-dark-textMuted uppercase tracking-wider mb-4">Integrity Fingerprint</h3>
                  <div className="bg-dark-bg p-3 rounded-lg border border-dark-border">
                    <p className="font-mono text-xs text-dark-accent break-all">{result.sha256}</p>
                  </div>
                  <div className="mt-4 flex items-center gap-2 text-sm text-dark-textMuted">
                    <CheckCircle className="w-4 h-4 text-dark-success" />
                    <span>Cryptographically verified</span>
                  </div>
                </div>
              </div>

              <div className="grid md:grid-cols-2 gap-6">
                {/* Breakdown */}
                <div className="card">
                  <h3 className="font-semibold text-lg text-white mb-6">Model Breakdown</h3>
                  <div className="space-y-5">
                    {result.class_scores && Object.entries(result.class_scores).map(([className, score]) => (
                      <div key={className}>
                        <div className="flex justify-between text-sm font-medium mb-2">
                          <span className="text-white">{className}</span>
                          <span className="text-dark-accent">{(score * 100).toFixed(1)}%</span>
                        </div>
                        <div className="w-full h-2 bg-dark-bg rounded-full overflow-hidden">
                          <div 
                            className="h-full bg-dark-accent opacity-80" 
                            style={{ width: `${score * 100}%` }}
                          ></div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Heatmap/Image */}
                <div className="card">
                  <div className="flex items-center justify-between mb-4">
                    <h3 className="font-semibold text-lg text-white">Forensic Evidence</h3>
                  </div>
                  <div className="bg-dark-bg rounded-lg border border-dark-border overflow-hidden">
                    {result.heatmap_base64 ? (
                      <img src={result.heatmap_base64} alt="Forensic Heatmap" className="w-full h-auto object-cover" />
                    ) : file ? (
                      <img src={URL.createObjectURL(file)} alt="Original Upload" className="w-full h-auto object-cover" />
                    ) : null}
                  </div>
                  {result.heatmap_base64 && (
                    <p className="text-xs text-dark-textMuted mt-3 text-center">
                      Grad-CAM activation heatmap showing regions of interest.
                    </p>
                  )}
                </div>
              </div>

              {/* Actions */}
              <div className="flex gap-4 pt-4">
                <button onClick={handleDownloadReport} className="btn-primary flex-1 flex items-center justify-center gap-2">
                  <Download className="w-5 h-5" />
                  Download Thorough PDF Report
                </button>
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}

export default App;
