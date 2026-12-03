Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 1 items.

=== ITEM id=f192dc0618c4944a ===
Gold sentences and facts:
Sentence 0: Shrek 2 is a 2004 American computer - animated fantasy film produced by DreamWorks Animation and directed by Andrew Adamson, Kelly Asbury and Conrad Vernon. It is the sequel to 2001's Shrek, with Mike Myers, Eddie Murphy and Cameron Diaz reprising their respective voice roles of Shrek, Donkey, and Fiona from the first film, joined by Antonio Banderas, Julie Andrews, John Cleese, Rupert Everett, and Jennifer Saunders. Sometime after the first film, Shrek, Donkey and Fiona go to visit Fiona's parents (voiced by Andrews and Cleese), while Shrek and Donkey discover that a greedy Fairy God Mother (voiced by Saunders) is plotting to destroy Shrek and Fiona's marriage so Fiona can marry her son, Prince Charming (voiced by Everett). Shrek and Donkey team up with a swashbuckling cat named Puss in Boots (voiced by Banderas) to stop her.
  Fact 0.0: Shrek 2 is a 2004 American computer-animated fantasy film.
  Fact 0.1: Shrek 2 was produced by DreamWorks Animation.
  Fact 0.2: Shrek 2 was directed by Andrew Adamson, Kelly Asbury and Conrad Vernon.
  Fact 0.3: Shrek 2 is the sequel to 2001's Shrek.
  Fact 0.4: Mike Myers, Eddie Murphy and Cameron Diaz reprise their voice roles of Shrek, Donkey and Fiona from the first film in Shrek 2.
  Fact 0.5: Antonio Banderas, Julie Andrews, John Cleese, Rupert Everett and Jennifer Saunders join the voice cast of Shrek 2.
  Fact 0.6: Sometime after the first film, Shrek, Donkey and Fiona go to visit Fiona's parents, who are voiced by Andrews and Cleese.
  Fact 0.7: Shrek and Donkey discover that a greedy Fairy God Mother, voiced by Saunders, is plotting to destroy Shrek and Fiona's marriage.
  Fact 0.8: The Fairy God Mother is plotting so Fiona can marry her son, Prince Charming, who is voiced by Everett.
  Fact 0.9: Shrek and Donkey team up with a swashbuckling cat named Puss in Boots, voiced by Banderas, to stop her.
Sentence 1: Mirrorball was a sitcom pilot in the United Kingdom directed by Adrian Edmondson and written by Jennifer Saunders. It originally aired on 22 December 2000.
  Fact 1.0: Mirrorball was a sitcom pilot in the United Kingdom.
  Fact 1.1: Mirrorball was directed by Adrian Edmondson.
  Fact 1.2: Mirrorball was written by Jennifer Saunders.
  Fact 1.3: Mirrorball originally aired on 22 December 2000.

Retrieved items:
<item 1>
Christopher Knights
Christopher Knights is an English voice actor, film editor and camera operator best known for providing the voice of Private the Penguin in Madagascar. He
worked on several DreamWorks films Shrek, Shrek 2, Shrek the Third and Shrek 4 - D. He started his filming career at Amblimation studios and worked on We're
Back! A Dinosaur's Story and Balto. When he joined DreamWorks he not only started his editing career but also his acting career. He worked on the Shrek series
as an associate editor and voice of the Three Blind Mice and Thelonious, Lord Farquad's Henchman. He worked many times with another English cameraman and voice
actor, Simon J. Smith.
</item 1>

<item 2>
Shrek the Third
Shrek the Third is a 2007 American computer - animated fantasy comedy film and the third installment in the Shrek franchise, produced by DreamWorks Animation.
It is the sequel to 2004's Shrek 2, and is the first in the series to be distributed by Paramount Pictures, which acquired DreamWorks Pictures, the former
parent of DreamWorks Animation, in 2006. Chris Miller and Raman Hui directed and co-directed the film, respectively, with the former also co-writing the
screenplay with Jeffrey Price, Peter S. Seaman, and Aron Warner. In addition to Mike Myers, Eddie Murphy, Cameron Diaz, Antonio Banderas, Rupert Everett, Julie
Andrews, and John Cleese, who reprise their roles from Shrek 2, the film also features Justin Timberlake in the role of Arthur Pendragon and Eric Idle as
Merlin. Harry Gregson - Williams composed the original music for the film. The story takes place eight months after the marriage of Shrek and Fiona in the first
film.
</item 2>

<item 3>
Shrek (franchise)
The Shrek franchise from DreamWorks Animation, based on William Steig's picture book Shrek!, consists of four computer - animated films including: Shrek (2001),
Shrek 2 (2004), Shrek the Third (2007), and Shrek Forever After (2010), with a fifth film planned for a 2019 or 2020 release. A short 4 - D film, Shrek 4 - D,
which originally was a theme park ride, was released in 2003.
</item 3>

<item 4>
Shrek
Mike Myers as Shrek Eddie Murphy as Donkey Cameron Diaz as Princess Fiona John Lithgow as Lord Farquaad Vincent Cassel as ``Monsieur ''Robin Hood Conrad Vernon
as Gingerbread Man Chris Miller as Geppetto / Magic Mirror Cody Cameron as Pinocchio / The Three Little Pigs Simon J. Smith as Three Blind Mice Christopher
Knights as Three Blind Mice and Thelonius Aron Warner as Big Bad Wolf Jim Cummings as Captain of the Guards Kathleen Freeman as Old Woman (Donkey's ex-owner)
Andrew Adamson as Duloc Mascot (a man dressed in a suit that looks like Lord Farquaad) Bobby Block as Baby Bear from the Three Bears Michael Galasso as Peter
Pan Elisa Gabrielli as additional voices
</item 4>

<item 5>
Shrek
"Shrek" premiered at the 2001 Cannes Film Festival, where it competed for the Palme d'Or, making it the first animated film since Disney's "Peter Pan" (1953) to
receive that honor. It was widely praised as an animated film that featured adult-oriented humor and themes, while catering to children at the same time. The
film was theatrically released in the United States on May 18, 2001, and grossed $484.4 million worldwide against production budget of $60 million. "Shrek" won
the first ever Academy Award for Best Animated Feature and was also nominated for Best Adapted Screenplay. It also earned six award nominations from the British
Academy of Film and Television Arts (BAFTA), ultimately winning Best Adapted Screenplay. The film's success helped establish DreamWorks Animation as a prime
competitor to Pixar in feature film computer animation, and three sequels were released—"Shrek 2" (2004), "Shrek the Third" (2007), and "Shrek Forever After"
(2010)—along with two holiday specials, a spin-off film, and a stage musical that kickstarted the "Shrek" franchise.
</item 5>

<item 6>
Shrek the Halls
Shrek the Halls is an American Christmas computer-animated comedy television special that premiered on the American television network ABC on Wednesday,
November 28, 2007. The thirty minute Christmas special was directed by Gary Trousdale and produced by DreamWorks Animation. Mike Myers, Eddie Murphy, Cameron
Diaz and Antonio Banderas reprised their roles from the feature films. This Christmas special takes place between "Shrek the Third" and "Shrek Forever After".
This television special was based on the children's book "Shrek!" by the writer William Steig, was published on October 17, 1990.
</item 6>

<item 7>
Shrek the Third
The story takes place eight months after the marriage of Shrek and Fiona in the first film. Reluctantly reigning over the kingdom of Far, Far Away, Shrek sets
out to find the next heir to the throne -- Fiona's cousin Artie, while Prince Charming is plotting to overthrow Shrek and become king.
</item 7>

<item 8>
Shrek 2
Shrek 2 is a 2004 American computer - animated fantasy film produced by DreamWorks Animation and directed by Andrew Adamson, Kelly Asbury and Conrad Vernon. It
is the sequel to 2001's Shrek, with Mike Myers, Eddie Murphy and Cameron Diaz reprising their respective voice roles of Shrek, Donkey, and Fiona from the first
film, joined by Antonio Banderas, Julie Andrews, John Cleese, Rupert Everett, and Jennifer Saunders. Sometime after the first film, Shrek, Donkey and Fiona go
to visit Fiona's parents (voiced by Andrews and Cleese), while Shrek and Donkey discover that a greedy Fairy God Mother (voiced by Saunders) is plotting to
destroy Shrek and Fiona's marriage so Fiona can marry her son, Prince Charming (voiced by Everett). Shrek and Donkey team up with a swashbuckling cat named Puss
in Boots (voiced by Banderas) to stop her.
</item 8>

<item 9>
List of Shrek characters
King Harold (voiced by John Cleese) was the king of Far Far Away, husband of Queen Lillian, father of Princess Fiona, and father in - law of Shrek.
</item 9>

<item 10>
Princess Fiona
Princess Fiona is a fictional main character who serves as the female lead in DreamWorks' animated Shrek film series. She made her first appearance in the first
film in the franchise, Shrek (2001), voiced by American actress Cameron Diaz.
</item 10>
=== END ITEM id=f192dc0618c4944a ===
