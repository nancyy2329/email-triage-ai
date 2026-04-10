class EmailAction:
    MARK_IMPORTANT = "mark_important"
    MARK_SPAM = "mark_spam"
    REPLY = "reply"

class EmailObservation:
    def init(self, email_text):
        self.email_text = email_text

class StepResult:
    def init(self, observation, reward, done):
        self.observation = observation
        self.reward = reward
        self.done = done

class EmailTriageEnv:
    def init(self):
        self.current_email = ""

    def reset(self):
        self.current_email = "New email received"
        return EmailObservation(self.current_email)

    def step(self, action):
        return StepResult(
            observation=EmailObservation("Processed"),
            reward=1,
            done=True
        )