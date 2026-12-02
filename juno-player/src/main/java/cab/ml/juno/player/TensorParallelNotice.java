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
package cab.ml.juno.player;

import cab.ml.juno.registry.ParallelismType;

/**
 * The startup statement for {@code --pType tensor}. No handler reads its tensor rank, so no
 * node slices its weights: every node loads and runs the whole model and the coordinator sums
 * the complete logit vectors. The mode costs N times one node's memory and compute and gives
 * no speedup.
 */
public final class TensorParallelNotice {

	public static final String TEXT = "--pType tensor does not split the model: every node loads and runs the "
			+ "whole model and the coordinator sums their logits. This costs N times the memory and compute of one "
			+ "node and gives no speedup; at a temperature above 0, sampling is sharper than on one node. "
			+ "Use --pType pipeline to split a model across nodes";

	private TensorParallelNotice() {
	}

	public static boolean applies(ParallelismType type) {
		return type == ParallelismType.TENSOR;
	}
}
