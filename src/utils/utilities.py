import tiktoken

def count_num_tokens(text: str) -> int:
  """
  Returns the number of tokens in the given text.
  Args:
    txt (str): The text to count tokens in.
    model (str, optional): The name of the GPT model to use. Defaults to the model specified in app config.
  
  Returns:
    int: The numbers of tokens in the text.
  """

  encoding = tiktoken.get_encoding("o200k_harmony")
  return len(encoding.encode(text))