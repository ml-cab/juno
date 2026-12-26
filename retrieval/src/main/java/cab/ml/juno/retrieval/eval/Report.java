/*
 * Copyright 2026 Dmytro Soloviov (soulaway)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package cab.ml.juno.retrieval.eval;

import java.time.Instant;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** The result of an {@link Evaluation}: per question set and arm, the rank of each question and the metrics. */
public final class Report {

	/**
	 * @param ranks per question, the rank (from 1) of the first answering passage, 0 when none is in the candidates
	 * @param top1  questions answered first
	 * @param top5  questions answered in the first five
	 * @param mrr   mean reciprocal rank (0 for a question not answered in the candidates)
	 */
	public record Result(String set, String arm, int[] ranks, int top1, int top5, double mrr) {

		static Result of(String set, String arm, int[] ranks) {
			int top1 = 0, top5 = 0;
			double rr = 0;
			for (int r : ranks) {
				top1 += r == 1 ? 1 : 0;
				top5 += r >= 1 && r <= 5 ? 1 : 0;
				rr += r == 0 ? 0 : 1.0 / r;
			}
			return new Result(set, arm, ranks, top1, top5, ranks.length == 0 ? 0 : rr / ranks.length);
		}
	}

	private final String title;
	private final String modelId;
	private final int corpusSize;
	private final int candidates;
	private final Instant created;
	private final Map<String, String> notes;
	private final Map<String, List<Question>> sets;
	private final List<String> arms;
	private final Map<String, Result> results;

	Report(String title, String modelId, int corpusSize, int candidates, Instant created, Map<String, String> notes,
			Map<String, List<Question>> sets, List<String> arms, List<Result> results) {
		this.title = title;
		this.modelId = modelId;
		this.corpusSize = corpusSize;
		this.candidates = candidates;
		this.created = created;
		this.notes = Map.copyOf(new LinkedHashMap<>(notes)).isEmpty() ? Map.of() : new LinkedHashMap<>(notes);
		this.sets = new LinkedHashMap<>(sets);
		this.arms = List.copyOf(arms);
		this.results = new LinkedHashMap<>();
		for (Result r : results)
			this.results.put(r.set() + "\t" + r.arm(), r);
	}

	public String title() {
		return title;
	}

	public String modelId() {
		return modelId;
	}

	public int corpusSize() {
		return corpusSize;
	}

	public int candidates() {
		return candidates;
	}

	public Instant created() {
		return created;
	}

	public Map<String, String> notes() {
		return notes;
	}

	public List<String> sets() {
		return new ArrayList<>(sets.keySet());
	}

	public List<Question> questions(String set) {
		return sets.get(set);
	}

	/** Arm labels in the order asked: the mode's name, {@code +R} when reranked. */
	public List<String> arms() {
		return arms;
	}

	public Result result(String set, String arm) {
		Result r = results.get(set + "\t" + arm);
		if (r == null)
			throw new IllegalArgumentException("no result for set " + set + ", arm " + arm);
		return r;
	}

	/** One table per set: arm, top-1, top-5, MRR and the ranks, as plain text. */
	public String toText() {
		StringBuilder b = new StringBuilder();
		b.append(title).append(": ").append(modelId).append(", ").append(corpusSize).append(" passages\n");
		notes.forEach((k, v) -> b.append(k).append(": ").append(v).append('\n'));
		for (String set : sets.keySet()) {
			int n = sets.get(set).size();
			b.append(String.format(Locale.ROOT, "%n%s (%d questions; rank of the first answering passage, 0 = not in %d)%n",
					set, n, candidates));
			b.append(String.format(Locale.ROOT, "  %-10s %6s %6s %6s   %s%n", "arm", "top-1", "top-5", "MRR", "ranks"));
			for (String arm : arms) {
				Result r = result(set, arm);
				StringBuilder ranks = new StringBuilder();
				for (int x : r.ranks())
					ranks.append(x == 0 ? "-" : String.valueOf(x)).append(' ');
				b.append(String.format(Locale.ROOT, "  %-10s %3d/%-2d %3d/%-2d %6.3f   %s%n", arm, r.top1(), n, r.top5(), n,
						r.mrr(), ranks.toString().strip()));
			}
		}
		return b.toString();
	}

	/** One line per set, arm and question: set, arm, question number, rank, question. */
	public String toTsv() {
		StringBuilder b = new StringBuilder("set\tarm\tquestion\trank\ttext\n");
		for (String set : sets.keySet())
			for (String arm : arms) {
				int[] ranks = result(set, arm).ranks();
				for (int i = 0; i < ranks.length; i++)
					b.append(set).append('\t').append(arm).append('\t').append(i + 1).append('\t').append(ranks[i])
							.append('\t').append(sets.get(set).get(i).text()).append('\n');
			}
		return b.toString();
	}
}
