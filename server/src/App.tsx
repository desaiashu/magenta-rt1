import { useState, useRef, useEffect } from 'react';
import { Sparkles, Loader2, Terminal } from 'lucide-react';
import { UploadPanel } from '@/components/UploadPanel';
import { PromptInput } from '@/components/PromptInput';
import { ParameterControls, type GenerationParams } from '@/components/ParameterControls';
import { ExperimentSelector } from '@/components/ExperimentSelector';
import { GeneratedFiles, type GeneratedFilesHandle } from '@/components/GeneratedFiles';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';

const DEFAULT_PARAMS: GenerationParams = {
  duration: 10,
  temperature: 1.1,
  topk: 40,
  guidance_weight: 5.0,
  style_mix: 8.0,
  style_noise: 0.0,
  vary_temp: 0.0,
  count: 1,
  tag: 'base',
};

function App() {
  const [prompt, setPrompt] = useState('');
  const [uploadedFiles, setUploadedFiles] = useState<string[]>([]);
  const [experiment, setExperiment] = useState('tosh-2-11');
  const [params, setParams] = useState<GenerationParams>(DEFAULT_PARAMS);
  const [generating, setGenerating] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [scriptOutput, setScriptOutput] = useState<string | null>(null);
  const generatedFilesRef = useRef<GeneratedFilesHandle>(null);
  const logRef = useRef<HTMLPreElement>(null);

  // Auto-scroll log to bottom
  useEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [scriptOutput]);

  const handleGenerate = async () => {
    if (!prompt.trim() && uploadedFiles.length === 0) {
      setStatus('Please enter a prompt or upload audio samples.');
      return;
    }

    setGenerating(true);
    setStatus('Generating...');
    setScriptOutput('');

    const prompts: string[] = [];
    if (prompt.trim()) prompts.push(prompt.trim());
    prompts.push(...uploadedFiles);

    try {
      const res = await fetch('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompts,
          experiment: experiment === '__base__' ? null : experiment,
          ...params,
        }),
      });

      if (!res.body) {
        setStatus('Error: No response stream');
        setGenerating(false);
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });

        // Parse SSE events from the buffer
        const lines = buffer.split('\n');
        buffer = lines.pop() || ''; // Keep incomplete line in buffer

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            try {
              const event = JSON.parse(line.slice(6));
              if (event.type === 'log') {
                setScriptOutput((prev) => (prev || '') + event.line + '\n');
              } else if (event.type === 'done') {
                if (event.success) {
                  setStatus(`Generated ${event.files?.length || 0} file(s) successfully!`);
                  generatedFilesRef.current?.refresh();
                  setUploadedFiles([]);
                } else {
                  setStatus(`Error: ${event.error}`);
                }
              }
            } catch {
              // Skip malformed JSON
            }
          }
        }
      }
    } catch (err) {
      setStatus(`Error: ${err}`);
      setScriptOutput((prev) => (prev || '') + `\n--- ERROR ---\n${err}\n`);
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div className="min-h-screen bg-background">
      {/* Header */}
      <header className="border-b border-border">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center gap-3">
          <div className="h-8 w-8 rounded-lg bg-gradient-to-br from-violet-500 to-fuchsia-500 flex items-center justify-center">
            <Sparkles className="h-4 w-4 text-white" />
          </div>
          <div>
            <h1 className="text-lg font-semibold tracking-tight">Magenta RT in the style of Tōsh</h1>
            <p className="text-xs text-muted-foreground">Slide the 'Style Mix' parameter all the way to the right to ignore prompts and just generate music off the fine-tuning data.</p>
          </div>
        </div>
      </header>

      {/* Main content */}
      <main className="max-w-7xl mx-auto px-6 py-6">
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Left column: Prompt & Upload */}
          <div className="space-y-4">
            <ExperimentSelector value={experiment} onChange={setExperiment} />
            <PromptInput value={prompt} onChange={setPrompt} />
            <UploadPanel uploadedFiles={uploadedFiles} onFilesChange={setUploadedFiles} />
          </div>

          {/* Center column: Parameters & Generate */}
          <div className="space-y-4">
            <ParameterControls params={params} onChange={setParams} />
            <Button
              className="w-full h-12 text-base font-semibold bg-gradient-to-r from-violet-600 to-fuchsia-600 hover:from-violet-700 hover:to-fuchsia-700 text-white shadow-lg shadow-violet-500/20 transition-all"
              onClick={handleGenerate}
              disabled={generating}
            >
              {generating ? (
                <>
                  <Loader2 className="mr-2 h-5 w-5 animate-spin" />
                  Generating...
                </>
              ) : (
                <>
                  <Sparkles className="mr-2 h-5 w-5" />
                  Generate
                </>
              )}
            </Button>
            {status && (
              <p className={`text-sm text-center ${status.startsWith('Error') ? 'text-red-400' : 'text-muted-foreground'}`}>
                {status}
              </p>
            )}
          </div>

          {/* Right column: Generated files */}
          <div>
            <GeneratedFiles ref={generatedFilesRef} />
          </div>
        </div>

        {/* Script output log */}
        {scriptOutput !== null && (
          <div className="mt-6">
            <Card>
              <CardHeader className="py-3">
                <div className="flex items-center justify-between">
                  <CardTitle className="flex items-center gap-2 text-sm">
                    <Terminal className="h-4 w-4" />
                    Script Output
                  </CardTitle>
                  {!generating && (
                    <button
                      onClick={() => setScriptOutput(null)}
                      className="text-xs text-muted-foreground hover:text-foreground transition-colors"
                    >
                      Clear
                    </button>
                  )}
                </div>
              </CardHeader>
              <CardContent className="pt-0">
                <pre
                  ref={logRef}
                  className="bg-black/80 text-green-400 text-xs font-mono rounded-md p-3 max-h-[200px] overflow-y-auto whitespace-pre-wrap break-all"
                >
                  {scriptOutput}
                  {generating && <span className="animate-pulse">▋</span>}
                </pre>
              </CardContent>
            </Card>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
