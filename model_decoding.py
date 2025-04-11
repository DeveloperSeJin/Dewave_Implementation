import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
from transformers import BartTokenizer, BartForConditionalGeneration, BartConfig
import math
import numpy as np
from types_ import *
from VQVAE import VectorQuantizer
from conformer import ConformerBlock

class ContrastiveLatentLoss(nn.Module):
    def __init__(self, gamma=0.07, seq_len =56, batch_size = 32):
        """
        Contrastive loss for aligning EEG Condition with Text Latent in Latent Diffusion Model (LDM).
        """
        super(ContrastiveLatentLoss, self).__init__()
        self.gamma = gamma
        # self.seq_len = seq_len
        # self.batch_size = batch_size

    def forward(self, text_latent, eeg_condition):
        """
        Args:
            text_latent (torch.Tensor): Latent representation of text (batch_size, latent_dim)
            eeg_condition (torch.Tensor): EEG-based Condition Vector (batch_size, latent_dim)
        
        Returns:
            torch.Tensor: Contrastive loss value
        """
        batch_size, seq_len, _ = text_latent.shape

        E = F.normalize(eeg_condition, dim=2)
        T = F.normalize(text_latent, dim=2)

        # (2) 각 문장 내 단어 간 similarity 계산
        # similarity: [batch_size, seq_len, seq_len]
        similarity = torch.matmul(E, T.transpose(1,2)) / self.gamma

        # (3) 정답 labels 생성 (각 단어가 동일 위치 단어와 매칭되도록)
        labels = torch.arange(seq_len).unsqueeze(0).repeat(batch_size,1).to(eeg_condition.device)
        # labels shape: [batch_size, seq_len] (정답은 항상 [0,1,...,seq_len-1])

        # (4) loss 계산을 위해 shape 변환
        similarity_flat = similarity.reshape(batch_size * seq_len, seq_len)
        labels_flat = labels.reshape(batch_size * seq_len)

        # (5) Contrastive loss 계산 (단어 수준 Contrastive loss)
        loss = F.cross_entropy(similarity_flat, labels_flat)
        
        return loss
    

    
class rawEEGEmbedder(nn.Module):
    def __init__(self, seq_len = 56, channel=105, dim_feedforward=512, d_model=512, num_heads=4, num_layers=3):
        super(rawEEGEmbedder, self).__init__()
        convs = []
        in_channels = channel   # 단일 채널 음성
        layer_defs = [
            # (out_ch, kernel_size, stride, padding)
            (64, 10, 5, 1),
            (64, 3, 2, 1),
            (128, 3, 2, 1),
            (128, 3, 2, 1),
            (512, 3, 2, 1),
            (512, 2, 2, 0),
        ]
        for (oc, k, s, p) in layer_defs:
            convs.append(nn.Conv1d(
                in_channels, oc, kernel_size=k, stride=s,
                padding=p, bias=True
            ))
            convs.append(nn.GELU())
            convs.append(nn.Dropout(p=0.1))
            in_channels = oc
        self.conv_layers = nn.Sequential(*convs)

        #  Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,  # 임의
            batch_first=True  # [B, S, C] 모드
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers
        )
        self.conv1x1 = nn.Conv1d(
            in_channels=seq_len,   # 입력 채널
            out_channels=seq_len, # 출력 채널
            kernel_size=1,            # 1x1 커널
            stride=1,
            padding=0,
            bias=True
        )

    def forward(self, x):
        B, C, S, T = x.shape
        x = x.reshape(B * S, C, T)

        conv_out = self.conv_layers(x)

        conv_out = conv_out.reshape(B, S, -1)

        transformer_out = self.transformer(conv_out)
        out = self.conv1x1(transformer_out)
        return out

class EEGEmbedder(nn.Module):
    def __init__(self, in_feature = 840, decoder_embedding_size = 512, additional_encoder_nhead=4, additional_encoder_dim_feedforward = 512):
        super(EEGEmbedder, self).__init__()
        self.additional_encoder_layer = nn.TransformerEncoderLayer(d_model=in_feature, nhead=additional_encoder_nhead,  dim_feedforward = additional_encoder_dim_feedforward, batch_first=True)
        self.additional_encoder = nn.TransformerEncoder(self.additional_encoder_layer, num_layers=3)
        
        # print('[INFO]adding positional embedding')
        # self.positional_embedding = PositionalEncoding(in_feature)

        self.fc1 = nn.Linear(in_feature, decoder_embedding_size)

    def forward(self,input_embeddings_batch,  input_masks_invert):
        """input_embeddings_batch: batch_size*Seq_len*840"""
        """input_mask: 1 is not masked, 0 is masked"""
        """input_masks_invert: 1 is masked, 0 is not masked"""

        # input_embeddings_batch = self.positional_embedding(input_embeddings_batch)
        # use src_key_padding_masks
        encoded_embedding = self.additional_encoder(input_embeddings_batch, src_key_padding_mask=input_masks_invert)

        # encoded_embedding = self.additional_encoder(input_embeddings_batch)
        encoded_embedding = F.relu(self.fc1(encoded_embedding))
        return encoded_embedding
    
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        layer_defs = [
            # (out_ch, kernel_size, stride, padding)
            (10, 3),
            (3, 2),
            (3, 2),
            (3, 2),
            (2, 2),
        ]
        layers = []
        for (k, s) in layer_defs:
            layers.append(ConformerBlock(
                encoder_dim=512,
                num_attention_heads=4,
                feed_forward_expansion_factor=512,
                conv_kernel_size = k,
                stride_size = s
                )
            )

        self.conformer = nn.Sequential(*layers)
        self.additional_encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=4,  dim_feedforward = 512, batch_first=True)
        self.additional_encoder = nn.TransformerEncoder(self.additional_encoder_layer, num_layers=3)
    def forward(self, x):
        conv_out = self.conformer(x)
        out = self.additional_encoder(conv_out)
        return out
    
class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.additional_encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=4,  dim_feedforward = 512, batch_first=True)
        self.additional_encoder = nn.TransformerEncoder(self.additional_encoder_layer, num_layers=3)
        layers = []
        # filters = 8
        prev_filters = 512
        # Build a sequence of 6 convolution layers
        layer_defs = [
            # (out_ch, kernel_size, stride, padding)
            (256, 3, 2, 2),
            (128, 3, 2, 2),
            (64, 3, 3, 2),
        ]
        for (oc, k, s, p) in layer_defs:
            layers.append(
                nn.Conv1d(
                    in_channels=prev_filters,
                    out_channels=oc,
                    kernel_size=k,
                    padding=p,
                    stride=s
                ), 
            )
            layers.append(nn.GELU())
            layers.append(nn.Dropout(p=0.1))
            prev_filters = oc
            # filters = filters // 2
            # Depending on your design choice, you could double filters or keep it constant:
            # filters *= 2  # Optionally increase filter size each layer

        self.conv_stack = nn.Sequential(*layers)

        self.up = nn.ConvTranspose1d(64, 512, kernel_size=3,stride=2)
        self.projector = nn.Linear(13, 56)

    def forward(self, x):
        transformer_out = self.additional_encoder(x)
        transformer_out = transformer_out.permute(0,2,1).contiguous()
        conv_out = self.conv_stack(transformer_out)
        out = self.up(conv_out)
        out = self.projector(out)
        out = out.permute(0,2,1).contiguous()
        return out

class Dewave(nn.Module):
    def __init__(self,
                 pretrained_layer,
                 input_type: str,
                #  in_channels: int,
                 embedding_dim: int,
                 num_embeddings: int,
                 hidden_dims: List = None,
                 beta: float = 0.25,
                 in_feature: int = 840, 
                 decoder_embedding_size: int = 512, 
                 additional_encoder_nhead: int=8, 
                 additional_encoder_dim_feedforward: int = 2048,
                 **kwargs) -> None:
        super(Dewave, self).__init__()

        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.beta = beta

        self.projector = nn.Linear(pretrained_layer.config.d_model, 512)

        if input_type == 'rawEEG':
            self.embedder = rawEEGEmbedder()
        else:
            self.embedder = EEGEmbedder()

        self.encoder = Encoder()
        self.decoder = Decoder()
        self.language_model = pretrained_layer
        self.vq_layer = VectorQuantizer(num_embeddings,
                                        embedding_dim,
                                        self.beta)
        
        self.contrastive_learning = ContrastiveLatentLoss()

    def encode(self, x):
        out = self.encoder(x)
        return out

    def decode(self, z_q):
        out = self.decoder(z_q)

        return out

    def forward(self, x, text,input_masks_batch,target_ids_batch, stage):
        x = self.embedder(x)

        z_c = self.encode(x)

        z_q, vq_loss = self.vq_layer(z_c)
        
        text_emb = self.language_model.model.encoder.embed_tokens(text)
        text_emb = self.projector(text_emb)

        if stage == 'pretrained':
            out = self.decode(z_q)
            # print(out.shape)
            recon_loss = F.mse_loss(out, x)
            loss = self.loss_function(text_embedding = text_emb,eeg_embedding = z_q, recon_loss = recon_loss, vq_loss=vq_loss)
        else:
            out = self.language_model(z_q)
            dec = self.language_model(inputs_embeds = z_q, attention_mask = input_masks_batch,
                                            return_dict = True, labels = target_ids_batch)
            loss = self.loss_function(recon_loss = out.loss, vq_loss = vq_loss)

        return out, loss
        # return out
    
    def loss_function(self, recon_loss, text_embedding = None, eeg_embedding = None, vq_loss=None, alpha = 0.1):

        if text_embedding != None or eeg_embedding != None:
            loss = recon_loss + alpha * self.contrastive_learning(text_embedding, eeg_embedding)
        else:
            loss = recon_loss + vq_loss

        return loss