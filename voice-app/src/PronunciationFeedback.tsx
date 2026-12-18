import { useState } from 'react'

export type PhoneResult = {
  arpa: string
  expected: string
  heard: string
  gop: number
  score: number
  status: 'good' | 'fair' | 'poor'
}

export type WordResult = {
  word: string
  score: number
  status: 'good' | 'fair' | 'poor'
  start?: number
  end?: number
  phones: PhoneResult[]
}

export type ScoreResult = {
  text: string
  score: number
  heard: string
  words: WordResult[]
}

export default function PronunciationFeedback({ result }: { result: ScoreResult }) {
  const [selected, setSelected] = useState<number | null>(null)
  const word = selected !== null ? result.words[selected] : null

  return (
    <div className="feedback">
      <p className="overall">
        Pronunciation score: <span className={`score-${scoreStatus(result.score)}`}>{result.score}%</span>
      </p>

      <div className="word-row">
        {result.words.map((w, i) => (
          <button
            key={i}
            type="button"
            className={`word word-${w.status} ${selected === i ? 'word-selected' : ''}`}
            onClick={() => setSelected(selected === i ? null : i)}
            title={`${w.score}%`}
          >
            {w.word}
          </button>
        ))}
      </div>
      <p className="hint">Click a word to see each sound. A ✓ with a low score means the sound was right but unclear.</p>

      {word && (
        <table className="phones">
          <thead>
            <tr>
              <th>Sound</th>
              <th>Heard</th>
              <th>Score</th>
            </tr>
          </thead>
          <tbody>
            {word.phones.map((p, i) => (
              <tr key={i} className={`phone-${p.status}`}>
                <td>/{p.expected}/</td>
                <td>{p.gop >= 0 ? '✓' : p.heard === '∅' ? 'missing' : `/${p.heard}/`}</td>
                <td>{p.score}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <p className="heard">Heard: /{result.heard}/</p>
    </div>
  )
}

function scoreStatus(score: number) {
  return score >= 70 ? 'good' : score >= 40 ? 'fair' : 'poor'
}
