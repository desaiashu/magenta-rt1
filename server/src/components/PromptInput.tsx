import { MessageSquare } from 'lucide-react';
import { Textarea } from '@/components/ui/textarea';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';

interface PromptInputProps {
  value: string;
  onChange: (value: string) => void;
}

export function PromptInput({ value, onChange }: PromptInputProps) {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <MessageSquare className="h-4 w-4" />
          Text Prompt
        </CardTitle>
      </CardHeader>
      <CardContent>
        <Textarea
          placeholder="Describe the music you want to generate... e.g. 'fast tempo techno with deep bass'"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          className="min-h-[100px] resize-none"
        />
      </CardContent>
    </Card>
  );
}
