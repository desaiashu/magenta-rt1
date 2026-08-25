import { useEffect, useState, useCallback, useImperativeHandle, forwardRef } from 'react';
import { Download, Play, Square, FolderOpen, RefreshCw, ChevronDown, ChevronRight } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';

interface GeneratedFile {
  name: string;
  path: string;
  experiment: string;
  size: number;
  modified: string;
}

interface GroupedFiles {
  [experiment: string]: GeneratedFile[];
}

export interface GeneratedFilesHandle {
  refresh: () => void;
}

export const GeneratedFiles = forwardRef<GeneratedFilesHandle>((_props, ref) => {
  const [files, setFiles] = useState<GroupedFiles>({});
  const [loading, setLoading] = useState(true);
  const [playingFile, setPlayingFile] = useState<string | null>(null);
  const [audio, setAudio] = useState<HTMLAudioElement | null>(null);
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({});

  const fetchFiles = useCallback(() => {
    setLoading(true);
    fetch('/api/generated')
      .then((res) => res.json())
      .then((data) => {
        setFiles(data.files || {});
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, []);

  useEffect(() => {
    fetchFiles();
  }, [fetchFiles]);

  // Expose refresh to parent
  useImperativeHandle(ref, () => ({
    refresh: fetchFiles,
  }));

  const toggleCollapse = (exp: string) => {
    setCollapsed((prev) => ({ ...prev, [exp]: !prev[exp] }));
  };

  const togglePlay = (file: GeneratedFile) => {
    if (playingFile === file.path) {
      audio?.pause();
      setPlayingFile(null);
      setAudio(null);
      return;
    }

    audio?.pause();
    const newAudio = new Audio(`/api/generated/${encodeURIComponent(file.path)}`);
    newAudio.play();
    newAudio.onended = () => {
      setPlayingFile(null);
      setAudio(null);
    };
    setPlayingFile(file.path);
    setAudio(newAudio);
  };

  const downloadFile = (file: GeneratedFile) => {
    const a = document.createElement('a');
    a.href = `/api/generated/${encodeURIComponent(file.path)}`;
    a.download = file.name;
    a.click();
  };

  const formatSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  // Sort experiments: most recently modified first
  const experiments = Object.keys(files).sort((a, b) => {
    const aLatest = files[a]?.[0]?.modified || '';
    const bLatest = files[b]?.[0]?.modified || '';
    return bLatest.localeCompare(aLatest);
  });
  const totalFiles = Object.values(files).reduce((sum, f) => sum + f.length, 0);

  return (
    <Card>
      <CardHeader>
        <div className="flex items-center justify-between">
          <CardTitle className="flex items-center gap-2">
            <FolderOpen className="h-4 w-4" />
            Generated Files
            {totalFiles > 0 && (
              <span className="text-xs font-normal text-muted-foreground">
                ({totalFiles})
              </span>
            )}
          </CardTitle>
          <Button variant="ghost" size="icon" onClick={fetchFiles} disabled={loading}>
            <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
          </Button>
        </div>
      </CardHeader>
      <CardContent>
        {experiments.length === 0 ? (
          <p className="text-sm text-muted-foreground text-center py-4">
            {loading ? 'Loading...' : 'No generated files yet'}
          </p>
        ) : (
          <div className="space-y-2 max-h-[500px] overflow-y-auto pr-1">
            {experiments.map((exp) => {
              const isCollapsed = collapsed[exp] ?? false;
              const expFiles = files[exp];
              return (
                <div key={exp} className="rounded-md border border-border overflow-hidden">
                  <button
                    onClick={() => toggleCollapse(exp)}
                    className="flex items-center gap-2 w-full px-3 py-2 text-left hover:bg-secondary/50 transition-colors"
                  >
                    {isCollapsed ? (
                      <ChevronRight className="h-3.5 w-3.5 text-muted-foreground shrink-0" />
                    ) : (
                      <ChevronDown className="h-3.5 w-3.5 text-muted-foreground shrink-0" />
                    )}
                    <span className="text-xs font-semibold uppercase tracking-wider">
                      {exp}
                    </span>
                    <span className="text-[10px] text-muted-foreground ml-auto">
                      {expFiles.length} file{expFiles.length !== 1 ? 's' : ''}
                    </span>
                  </button>
                  {!isCollapsed && (
                    <div className="border-t border-border">
                      {expFiles.map((file) => (
                        <div
                          key={file.path}
                          className="flex items-center gap-2 px-3 py-1.5 text-sm group hover:bg-secondary/30 transition-colors"
                        >
                          <button
                            onClick={() => togglePlay(file)}
                            className="text-muted-foreground hover:text-foreground transition-colors shrink-0"
                          >
                            {playingFile === file.path ? (
                              <Square className="h-3.5 w-3.5 fill-current" />
                            ) : (
                              <Play className="h-3.5 w-3.5 fill-current" />
                            )}
                          </button>
                          <span className="truncate flex-1 font-mono text-xs">
                            {file.name}
                          </span>
                          <span className="text-[10px] text-muted-foreground shrink-0">
                            {formatSize(file.size)}
                          </span>
                          <button
                            onClick={() => downloadFile(file)}
                            className="text-muted-foreground hover:text-foreground transition-colors opacity-0 group-hover:opacity-100 shrink-0"
                          >
                            <Download className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </CardContent>
    </Card>
  );
});

GeneratedFiles.displayName = 'GeneratedFiles';
