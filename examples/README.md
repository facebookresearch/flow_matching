# Flow matching examples

> **Prerequisites:** The 2D notebooks run on CPU or a single GPU with the core `flow_matching` package (`torch >= 2.1.2`), `matplotlib`, `tqdm` (progress bars in the discrete, multimodal, sphere, and flat-torus notebooks), and `scikit-learn` (for `make_moons` notebooks). The [image trainer](image/) requires `torch >= 2.5.0` plus `examples/image/requirements.txt` (auto-downloads CIFAR-10 on a single GPU). The [text trainer](text/) requires `torch >= 2.5.0` plus `examples/text/environment.yml`; its default config uses 8 GPUs and FineWeb-EDU, so for a single GPU pass `compute.ngpus=1 data.train=wikitext103` and a smaller `training.batch_size`.

## Image

[Flow matching on images](image/): pixel-space image generation on CIFAR-10 and face-blurred ImageNet using continuous and discrete flow matching (includes [load_model_checkpoint.ipynb](image/load_model_checkpoint.ipynb) for checkpoint loading).

## Text

[Flow matching on text](text/): text generation on FineWeb-EDU / WikiText-103 using discrete flow matching.

## Notebooks

| Notebook | Description |
| --- | --- |
| [standalone_flow_matching.ipynb](standalone_flow_matching.ipynb) | A concise flow matching example (unconditional and conditional) built in pure PyTorch. |
| [standalone_discrete_flow_matching.ipynb](standalone_discrete_flow_matching.ipynb) | A concise discrete flow matching example built in pure PyTorch. |
| [2d_flow_matching.ipynb](2d_flow_matching.ipynb) | 2D continuous flow matching on the checkerboard dataset using `ConditionalFlowMatchingLoss`, `ODESolver` likelihood, and post-training `ScheduleTransformedModel`. |
| [2d_cnf_maximum_likelihood.ipynb](2d_cnf_maximum_likelihood.ipynb) | 2D continuous normalizing flow trained by maximum likelihood via `ODESolver.compute_likelihood(enable_grad=True)`. |
| [2d_discrete_flow_matching.ipynb](2d_discrete_flow_matching.ipynb) | 2D discrete flow matching example on the checkerboard dataset using `flow_matching`. |
| [2d_multimodal_flow_matching.ipynb](2d_multimodal_flow_matching.ipynb) | 2D multimodal (discrete-continuous) flow matching on the checkerboard dataset composing `MixturePathGeneralizedKL` and `ConditionalFlowMatchingLoss`. |
| [2d_riemannian_flow_matching_flat_torus.ipynb](2d_riemannian_flow_matching_flat_torus.ipynb) | 2D Riemannian flow matching on a flat torus using `flow_matching`. |
| [2d_riemannian_flow_matching_sphere.ipynb](2d_riemannian_flow_matching_sphere.ipynb) | 2D Riemannian flow matching on a sphere using `flow_matching`. |
| [2d_riemannian_flow_matching_product_manifold.ipynb](2d_riemannian_flow_matching_product_manifold.ipynb) | Riemannian flow matching on a product manifold (S² × S¹) using `ProductManifold` and `ConditionalFlowMatchingLoss`. |
| [2d_mean_flows.ipynb](2d_mean_flows.ipynb) | 2D MeanFlows for one-step and few-step checkerboard generation using `sample_logit_normal` and `flow_matching`. |
| [2d_rectified_flows.ipynb](2d_rectified_flows.ipynb) | 2D Reflow (`sample_u_shaped`) and simulation-free minibatch OT coupling (`sample_ot_coupling`) for few-step checkerboard generation using `flow_matching`. |
