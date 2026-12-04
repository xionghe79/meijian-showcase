"""Bounded, local-only self reports; no clinical approval or model transport."""
from datetime import datetime, timezone
from secrets import token_urlsafe
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

QUESTION_VERSION = 'meijian.advice.questions.v1'
CONSENT_VERSION = 'meijian.advice.consent.v1'
TARGET = ('NASOLABIAL_FOLD', 'nasolabial_fold_segment', 'crease', 'visible')
PURPOSE = '仅在本次报告中组织基础护理、观察记录与咨询准备；自述不用于诊断。独立于照片同意，可跳过或撤回；仅会话内存，不默认外传或保存。'
QUESTIONS = (
    ('goal', '关注目标', '按本人目标组织说明', ('understand', 'basic_care', 'record_changes', 'consultation_preparation')),
    ('changes', '变化自述', '记录本人观察到的变化，不推断原因', ('recent_change', 'longstanding', 'expression_related', 'none')),
    ('symptoms', '相关症状或项目后变化', '供后续识别信息缺口，不批准美容或医疗方向', ('discomfort', 'sudden_change', 'after_procedure', 'none')),
    ('care_habits', '基础护理习惯', '避免假设已有护理行为', ('sun_protection', 'moisturizing', 'both', 'none')),
    ('preference', '说明偏好', '按本人偏好组织基础信息', ('simple_routine', 'observation_only', 'consultation_preparation')),
)
OPTIONS = {q[0]: q[3] for q in QUESTIONS}


class AnswerInput(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    question_id: Literal['goal', 'changes', 'symptoms', 'care_habits', 'preference']
    status: Literal['not_asked', 'unknown', 'declined', 'reported_negative', 'reported_positive']
    value: str | None = Field(default=None, max_length=40)

    @model_validator(mode='after')
    def valid_answer(self):
        if self.status == 'reported_positive':
            if self.value not in OPTIONS[self.question_id] or self.value == 'none':
                raise ValueError('INVALID_ANSWER_OPTION')
        elif self.status == 'reported_negative':
            if 'none' not in OPTIONS[self.question_id] or self.value != 'none':
                raise ValueError('INVALID_NEGATIVE_ANSWER')
        elif self.value is not None:
            raise ValueError('ANSWER_STATE_HAS_NO_VALUE')
        return self


class ContextInput(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    source_request_id: str = Field(min_length=1, max_length=64)
    source_report_token: str = Field(min_length=1, max_length=64)
    question_version: str = Field(min_length=1, max_length=64)
    consent_version: str = Field(min_length=1, max_length=64)
    expected_context_revision: StrictInt = Field(ge=0)
    personal_information_consent: StrictBool
    answers: list[AnswerInput] = Field(default_factory=list, max_length=5)

    @model_validator(mode='after')
    def unique_answers(self):
        if len({a.question_id for a in self.answers}) != len(self.answers):
            raise ValueError('DUPLICATE_ANSWER')
        if not self.personal_information_consent and self.answers:
            raise ValueError('CONSENT_REQUIRED')
        return self


def bound_context(value, report):
    current = value.get('advice_context')
    if current is None or current['source_request_id'] != report.request_id or value.get('advice_source') is not value['actual_result']:
        current = dict(source_request_id=report.request_id, source_report_token=token_urlsafe(32),
                       question_version=QUESTION_VERSION, consent_version=CONSENT_VERSION, context_id=token_urlsafe(24), context_revision=0,
                       personal_information_consent=False, answers=[])
        value['advice_context'] = current
        value['advice_source'] = value['actual_result']
    return current


def questions(current):
    return dict(current, purpose=PURPOSE, questions=[dict(question_id=k, label=label, reason=reason,
                options=list(options), optional=True) for k, label, reason, options in QUESTIONS])


def replace_context(current, body):
    supplied = {a.question_id: a for a in body.answers}
    answers = []
    if body.personal_information_consent:
        for key in OPTIONS:
            answer = supplied.get(key)
            answers.append(dict(question_id=key, status=answer.status if answer else 'not_asked',
                value=answer.value if answer else None, answer_id=token_urlsafe(18),
                question_version=QUESTION_VERSION, source='user_report',
                reported_at=datetime.now(timezone.utc).isoformat() if answer else None))
    return dict(current, context_revision=current['context_revision'] + 1,
                personal_information_consent=body.personal_information_consent, answers=answers)
