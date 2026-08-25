import { SlidersHorizontal } from 'lucide-react';
import { Slider } from '@/components/ui/slider';
import { Label } from '@/components/ui/label';
import { Input } from '@/components/ui/input';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';

export interface GenerationParams {
  duration: number;
  temperature: number;
  topk: number;
  guidance_weight: number;
  style_mix: number;
  style_noise: number;
  vary_temp: number;
  count: number;
  tag: string;
}

interface ParameterControlsProps {
  params: GenerationParams;
  onChange: (params: GenerationParams) => void;
}

interface ParamSliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  description?: string;
  onChange: (value: number) => void;
}

function ParamSlider({ label, value, min, max, step, description, onChange }: ParamSliderProps) {
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <Label className="text-xs">{label}</Label>
        <Input
          type="number"
          className="h-7 w-20 text-xs text-right"
          value={value}
          min={min}
          max={max}
          step={step}
          onChange={(e) => onChange(Number(e.target.value))}
        />
      </div>
      <Slider
        value={[value]}
        min={min}
        max={max}
        step={step}
        onValueChange={([v]) => onChange(v)}
      />
      {description && (
        <p className="text-[10px] text-muted-foreground">{description}</p>
      )}
    </div>
  );
}

export function ParameterControls({ params, onChange }: ParameterControlsProps) {
  const update = (key: keyof GenerationParams, value: number | string) => {
    onChange({ ...params, [key]: value });
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <SlidersHorizontal className="h-4 w-4" />
          Generation Parameters
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <ParamSlider
          label="Duration (s)"
          value={params.duration}
          min={5}
          max={120}
          step={5}
          description="Length of generated audio"
          onChange={(v) => update('duration', v)}
        />
        <ParamSlider
          label="Temperature"
          value={params.temperature}
          min={0.1}
          max={2.0}
          step={0.05}
          description="Higher = more random, lower = more conservative"
          onChange={(v) => update('temperature', v)}
        />
        <ParamSlider
          label="Top-K"
          value={params.topk}
          min={1}
          max={200}
          step={1}
          description="Higher = more variety, lower = more focused"
          onChange={(v) => update('topk', v)}
        />
        <ParamSlider
          label="Guidance Weight"
          value={params.guidance_weight}
          min={0}
          max={20}
          step={0.5}
          description="Higher = stronger style adherence"
          onChange={(v) => update('guidance_weight', v)}
        />
        <ParamSlider
          label="Style Mix"
          value={params.style_mix}
          min={0}
          max={10}
          step={0.5}
          description="0 = prompt only, higher = more fine-tuning data influence"
          onChange={(v) => update('style_mix', v)}
        />
        <ParamSlider
          label="Style Noise"
          value={params.style_noise || 0}
          min={0}
          max={1.0}
          step={0.05}
          description="Adds random variation to style per clip"
          onChange={(v) => update('style_noise', v)}
        />
        <ParamSlider
          label="Vary Temp"
          value={params.vary_temp || 0}
          min={0}
          max={1.0}
          step={0.05}
          description="Randomizes temperature per clip (+/- value)"
          onChange={(v) => update('vary_temp', v)}
        />
        <div className="grid grid-cols-2 gap-4">
          <div className="space-y-2">
            <Label className="text-xs">Count</Label>
            <Input
              type="number"
              className="h-9 text-sm"
              value={params.count}
              min={1}
              max={10}
              onChange={(e) => update('count', Number(e.target.value))}
            />
          </div>
          <div className="space-y-2">
            <Label className="text-xs">Model Size</Label>
            <Select value={params.tag} onValueChange={(v) => update('tag', v)}>
              <SelectTrigger className="h-9 text-sm">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="base">Base</SelectItem>
                <SelectItem value="large">Large</SelectItem>
              </SelectContent>
            </Select>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
