export interface Lesson {
  id: string;
  kind: "improve" | "strength";
  title: string;
  impact: number;
  detail: string;
  advice: string;
}

export interface Highlights {
  reused: string[];
  certainty: string[];
  hedges: string[];
}

export interface Analysis {
  score: number;
  percentile: number;
  winner_median_percentile: number;
  word_count: number;
  has_op: boolean;
  improve: Lesson[];
  strengths: Lesson[];
  highlights: Highlights;
}
