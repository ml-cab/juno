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
package cab.ml.juno.node;

import cab.ml.juno.lora.LoraAdapterCatalog;

/**
 * A handler that plays LoRA adapters unmerged and can pick them per request: after {@link #serveAdapters}, each
 * forward pass applies {@code catalog.resolve(selection of its request)} instead of the one set it was loaded
 * with (see {@link LoraRequestSelections}).
 */
public interface LoraServingHandler {

	void serveAdapters(LoraAdapterCatalog catalog);
}
