"""PyTorch models: Attention-enabled seq2seq LSTM and baseline LSTM."""
import torch
import torch.nn as nn


class LuongAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size

    def forward(self, decoder_hidden, encoder_outputs):
        # decoder_hidden: (batch, hidden)
        # encoder_outputs: (batch, seq, hidden)
        # score = encoder_outputs @ decoder_hidden.unsqueeze(-1)
        dec = decoder_hidden.unsqueeze(-1)  # (b, h, 1)
        scores = torch.bmm(encoder_outputs, dec).squeeze(-1)  # (b, seq)
        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs).squeeze(1)  # (b, h)
        return context, attn_weights


class AttentionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=1, dropout=0.1, horizon=24):
        super().__init__()
        self.hidden_size = hidden_size
        self.horizon = horizon
        self.encoder = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.decoder_cell = nn.LSTMCell(1, hidden_size)
        self.attn = LuongAttention(hidden_size)
        self.out = nn.Linear(hidden_size * 2, 1)

    def forward(self, x, teacher_forcing_y=None, teacher_forcing_prob=0.5):
        # x: (batch, seq, input_size)
        batch = x.size(0)
        enc_out, (h, c) = self.encoder(x)  # enc_out: (b, seq, h)
        h = h[-1]
        c = c[-1]

        # start token = last observed target value
        last_target = x[:, -1, 0].unsqueeze(-1)
        outputs = []
        decoder_hidden = h
        decoder_cell_state = c
        input_t = last_target
        for t in range(self.horizon):
            decoder_hidden, decoder_cell_state = self.decoder_cell(input_t.squeeze(-1), (decoder_hidden, decoder_cell_state))
            context, _ = self.attn(decoder_hidden, enc_out)
            combined = torch.cat([decoder_hidden, context], dim=-1)
            out_t = self.out(combined)
            outputs.append(out_t)
            if teacher_forcing_y is not None and torch.rand(1).item() < teacher_forcing_prob:
                input_t = teacher_forcing_y[:, t].unsqueeze(-1)
            else:
                input_t = out_t

        return torch.cat(outputs, dim=1).squeeze(-1)


class BaselineLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.1, horizon=24):
        super().__init__()
        self.horizon = horizon
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.proj = nn.Linear(hidden_size, horizon)

    def forward(self, x):
        # x: (batch, seq, input_size)
        _, (h, _) = self.lstm(x)
        h = h[-1]
        out = self.proj(h)
        return out
