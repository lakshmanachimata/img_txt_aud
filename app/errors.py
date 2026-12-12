class UserInputError(Exception):
    """The upload cannot be processed as submitted."""


class PipelineError(Exception):
    """A model or file step failed."""


class CancelledJob(Exception):
    """The caller cancelled the job."""
