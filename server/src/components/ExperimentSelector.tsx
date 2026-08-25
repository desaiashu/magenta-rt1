import { useEffect, useState } from 'react';
import { FlaskConical } from 'lucide-react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';

interface ExperimentSelectorProps {
  value: string;
  onChange: (value: string) => void;
}

export function ExperimentSelector({ value, onChange }: ExperimentSelectorProps) {
  const [experiments, setExperiments] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch('/api/experiments')
      .then((res) => res.json())
      .then((data) => {
        setExperiments(data.experiments || []);
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, []);

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <FlaskConical className="h-4 w-4" />
          Experiment
        </CardTitle>
      </CardHeader>
      <CardContent>
        <Select value={value} onValueChange={onChange}>
          <SelectTrigger className="w-full">
            <SelectValue placeholder={loading ? 'Loading...' : 'Select experiment'} />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="__base__">Base Model (no fine-tune)</SelectItem>
            {experiments.map((exp) => (
              <SelectItem key={exp} value={exp}>
                {exp}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        {value && value !== '__base__' && (
          <p className="mt-2 text-xs text-muted-foreground">
            Using fine-tuned checkpoint: <span className="font-mono">{value}</span>
          </p>
        )}
      </CardContent>
    </Card>
  );
}
