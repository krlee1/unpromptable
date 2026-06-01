import numpy as np
import torch


class DDPMDeletionLoss:
    def __init__(self, gamma, sigma):
        self.all_gamma = gamma
        self.all_sigma = sigma
        self.cnt_projection = 0
        self.cnt_total = 0

    def importance_sampling_with_mixture(
        self,
        unet,
        timesteps,
        noise,
        conditioning,
        all_samples_dict,
        deletion_samples_dict,
        lambd,
    ):
        gamma = self.all_gamma[timesteps]
        sigma = self.all_sigma[timesteps]

        batch_size = all_samples_dict["noisy_latents"].shape[0]
        all_mask = torch.rand(batch_size, device=timesteps.device) > lambd
        deletion_mask = ~all_mask

        mixture_samples = torch.empty_like(all_samples_dict["noisy_latents"])
        mixture_samples[all_mask] = all_samples_dict["noisy_latents"][all_mask]
        mixture_samples[deletion_mask] = deletion_samples_dict["noisy_latents"][
            deletion_mask
        ]
        mixture_noise_preds = unet(
            mixture_samples, timesteps, **conditioning, return_dict=False
        )[0]

        epsilon_x = (
            mixture_samples - gamma[:, None, None, None] * all_samples_dict["og_latents"]
        ) / sigma[:, None, None, None]
        epsilon_a = (
            mixture_samples
            - gamma[:, None, None, None] * deletion_samples_dict["og_latents"]
        ) / sigma[:, None, None, None]

        loss_x = (mixture_noise_preds - epsilon_x) ** 2
        loss_a = (mixture_noise_preds - epsilon_a) ** 2

        sum_dims = list(range(1, mixture_samples.dim()))
        dist_x = (
            mixture_samples - gamma[:, None, None, None] * all_samples_dict["og_latents"]
        ) ** 2
        dist_x = torch.sum(dist_x, dim=sum_dims) / (2 * (sigma**2))

        dist_a = (
            mixture_samples
            - gamma[:, None, None, None] * deletion_samples_dict["og_latents"]
        ) ** 2
        dist_a = torch.sum(dist_a, dim=sum_dims) / (2 * (sigma**2))

        ratio_a_x = torch.exp(dist_x - dist_a)
        ratio_x_a = torch.exp(dist_a - dist_x)

        importance_weight_x = 1 / ((1 - lambd) + lambd * ratio_a_x)
        importance_weight_a = 1 / ((1 - lambd) * ratio_x_a + lambd)

        weighted_loss_x = importance_weight_x[:, None, None, None] * loss_x
        weighted_loss_a = importance_weight_a[:, None, None, None] * loss_a

        return (
            None,
            loss_x,
            loss_a,
            importance_weight_x,
            importance_weight_a,
            weighted_loss_x,
            weighted_loss_a,
        )

    def double_forward_with_neg_del(
        self,
        unet,
        timesteps,
        noise,
        conditioning,
        all_samples_dict,
        deletion_samples_dict,
    ):
        all_noise_preds = unet(
            all_samples_dict["noisy_latents"], timesteps, **conditioning, return_dict=False
        )[0]
        loss_x = (all_noise_preds - noise) ** 2

        deletion_noise_preds = unet(
            deletion_samples_dict["noisy_latents"],
            timesteps,
            **conditioning,
            return_dict=False,
        )[0]
        loss_a = (deletion_noise_preds - noise) ** 2

        return None, loss_x, loss_a, None, None, loss_x, loss_a

    def erasediff(
        self,
        unet,
        timesteps,
        noise,
        conditioning,
        all_samples_dict,
        deletion_samples_dict,
    ):
        all_noise_preds = unet(
            all_samples_dict["noisy_latents"], timesteps, **conditioning, return_dict=False
        )[0]
        loss_x = (all_noise_preds - noise) ** 2

        deletion_noise_preds = unet(
            deletion_samples_dict["noisy_latents"],
            timesteps,
            **conditioning,
            return_dict=False,
        )[0]
        uniform_noise = torch.rand_like(deletion_noise_preds)
        loss_a = (deletion_noise_preds - uniform_noise) ** 2

        return None, loss_x, loss_a, None, None, loss_x, loss_a

    def simple_neg_del(
        self,
        unet,
        timesteps,
        noise,
        conditioning,
        all_samples_dict,
        deletion_samples_dict,
        superfactor,
    ):
        deletion_noise_preds = unet(
            deletion_samples_dict["noisy_latents"],
            timesteps,
            **conditioning,
            return_dict=False,
        )[0]
        loss_a = (deletion_noise_preds - noise) ** 2
        loss = -superfactor * loss_a

        return loss, None, loss_a, None, None, None, None

    def naive_del(
        self,
        unet,
        timesteps,
        noise,
        conditioning,
        all_samples_dict,
        deletion_samples_dict,
    ):
        all_noise_preds = unet(
            all_samples_dict["noisy_latents"], timesteps, **conditioning, return_dict=False
        )[0]
        loss_x = (all_noise_preds - noise) ** 2
        return loss_x, loss_x, None, None, None, None, None

    def modified_noise_obj(
        self,
        unet,
        timesteps,
        noise,
        conditioning,
        all_samples_dict,
        deletion_samples_dict,
        superfactor,
    ):
        gamma = self.all_gamma[timesteps]
        sigma = self.all_sigma[timesteps]

        all_noise_preds = unet(
            all_samples_dict["noisy_latents"], timesteps, **conditioning, return_dict=False
        )[0]
        loss_x = (all_noise_preds - noise) ** 2

        deletion_noise_preds = unet(
            deletion_samples_dict["noisy_latents"],
            timesteps,
            **conditioning,
            return_dict=False,
        )[0]
        modified_noises = (
            deletion_samples_dict["noisy_latents"]
            - gamma[:, None, None, None] * all_samples_dict["og_latents"]
        ) / sigma[:, None, None, None]
        loss_a = (deletion_noise_preds - modified_noises) ** 2
        loss = loss_x + superfactor * loss_a

        return loss, loss_x, loss_a, None, None, None, None

    def modified_noise_obj_modify_single(
        self,
        unet,
        timesteps,
        noise,
        conditioning,
        all_samples_dict,
        deletion_samples_dict,
        surrogate_samples_dict,
        superfactor,
    ):
        del superfactor

        gamma = self.all_gamma[timesteps]
        sigma = self.all_sigma[timesteps]
        alpha = (1.0 - timesteps.float() / 20000).view(noise.shape[0], 1, 1, 1)
        alpha = alpha.to(noise.device)

        all_noise_preds = unet(
            all_samples_dict["noisy_latents"], timesteps, **conditioning, return_dict=False
        )[0]
        loss_x = (all_noise_preds - noise) ** 2

        deletion_noise_preds = unet(
            deletion_samples_dict["noisy_latents"],
            timesteps,
            **conditioning,
            return_dict=False,
        )[0]
        modified_noises = (
            deletion_samples_dict["noisy_latents"]
            - gamma[:, None, None, None] * surrogate_samples_dict["og_latents"]
        ) / sigma[:, None, None, None]
        loss_a = (deletion_noise_preds - modified_noises) ** 2
        loss = alpha * loss_x + (1 - alpha) * loss_a

        return loss, loss_x, loss_a, None, None, None, None

    @staticmethod
    def flatten_grads(grads):
        flat_grads = []
        shapes = []
        for grad in grads:
            flat_grads.append(grad.view(-1))
            shapes.append(grad.size())
        return torch.cat(flat_grads), shapes

    @staticmethod
    def unflatten_grads(grads, shapes):
        unflattened_grads = []
        start = 0
        for shape in shapes:
            length = np.prod(shape)
            unflattened_grads.append(grads[start : start + length].view(shape))
            start += length
        return unflattened_grads

    def project_grad_onto(self, grad, onto):
        self.cnt_total += 1
        denom = torch.norm(onto.flatten()) ** 2
        denom = denom.clamp_min(torch.finfo(onto.dtype).eps)
        similarity = torch.dot(grad.flatten(), onto.flatten()) / denom
        if similarity.item() < 0:
            self.cnt_projection += 1
            return grad - similarity * onto
        return grad

    def apply_pcgrad_update(self, unlearn_grads, retain_grads):
        flat_unlearn_grad, unlearn_shapes = self.flatten_grads(unlearn_grads)
        flat_retain_grad, _ = self.flatten_grads(retain_grads)

        updated_unlearn_grad = self.project_grad_onto(
            flat_unlearn_grad, flat_retain_grad
        )
        updated_retain_grad = self.project_grad_onto(
            flat_retain_grad, flat_unlearn_grad
        )

        unlearn_grads_updated = self.unflatten_grads(
            updated_unlearn_grad, unlearn_shapes
        )
        retain_grads_updated = self.unflatten_grads(
            updated_retain_grad, unlearn_shapes
        )
        return unlearn_grads_updated, retain_grads_updated

    def modified_noise_obj_modify(
        self,
        unet,
        timesteps,
        noise,
        conditioning,
        all_samples_dict,
        deletion_samples_dict,
        surrogate_samples_dict,
        optimizer,
        accelerator,
        lr_scheduler,
        superfactor,
    ):
        del superfactor

        gamma = self.all_gamma[timesteps]
        sigma = self.all_sigma[timesteps]

        batch_size = noise.shape[0]
        alpha = 1.0 - timesteps.float() / 20000
        alpha_view = (alpha / (1 - alpha + 1e-6)).view(batch_size, 1, 1, 1)
        alpha_view = alpha_view.to(noise.device)

        optimizer.zero_grad()
        deletion_noise_preds = unet(
            deletion_samples_dict["noisy_latents"],
            timesteps,
            **conditioning,
            return_dict=False,
        )[0]
        modified_noises = (
            deletion_samples_dict["noisy_latents"]
            - gamma[:, None, None, None] * surrogate_samples_dict["og_latents"]
        ) / sigma[:, None, None, None]
        loss_a = (deletion_noise_preds - modified_noises) ** 2

        loss_a_sum = loss_a.sum() / batch_size
        accelerator.backward(loss_a_sum, retain_graph=True)
        forget_grads = [param.grad.detach().clone() for param in unet.parameters()]

        optimizer.zero_grad()
        all_noise_preds = unet(
            all_samples_dict["noisy_latents"], timesteps, **conditioning, return_dict=False
        )[0]
        loss_x = alpha_view * ((all_noise_preds - noise) ** 2)

        loss_x_sum = loss_x.sum() / batch_size
        accelerator.backward(loss_x_sum, retain_graph=True)
        remember_grads = [param.grad.detach().clone() for param in unet.parameters()]

        self.cnt_projection = 0
        self.cnt_total = 0
        updated_forget_grads, _ = self.apply_pcgrad_update(
            forget_grads, remember_grads
        )

        for param, forget_grad, remember_grad in zip(
            unet.parameters(), updated_forget_grads, remember_grads
        ):
            if param.grad is not None:
                param.grad.data = (forget_grad + remember_grad).data.clone()

        loss = loss_a + loss_x

        accelerator.clip_grad_norm_(unet.parameters(), 1.0)
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()

        return loss, loss_x, loss_a, None, None, None, None
