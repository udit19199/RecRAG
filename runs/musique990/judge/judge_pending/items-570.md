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

=== ITEM id=52e9364a3e8ed104 ===
Gold sentences and facts:
Sentence 0: Mila Kunis voices Meg Griffin. Kunis won the role after auditions and a slight rewrite of the character, in part due to her performance on That '70s Show. MacFarlane called Kunis back after her first audition, instructing her to speak slower, and then told her to come back another time and enunciate more. Once she claimed that she had it under control, MacFarlane hired her. Kunis described her character as ``the scapegoat ''. She further explained,`` Meg gets picked on a lot. But it's funny. It's like the middle child. She is constantly in the state of being an awkward 14 - year - old, when you're kind of going through puberty and what - not. She's just in a perpetual mode of humiliation. And it's fun.''
  Fact 0.0: Mila Kunis voices Meg Griffin.
  Fact 0.1: Kunis won the role after auditions and a slight rewrite of the character.
  Fact 0.2: Kunis won the role in part due to her performance on That '70s Show.
  Fact 0.3: MacFarlane called Kunis back after her first audition.
  Fact 0.4: MacFarlane instructed Kunis to speak slower at the callback.
  Fact 0.5: MacFarlane told Kunis to come back another time and enunciate more.
  Fact 0.6: Once Kunis claimed she had it under control, MacFarlane hired her.
  Fact 0.7: Kunis described her character Meg as the scapegoat.
  Fact 0.8: Kunis said Meg gets picked on a lot.
  Fact 0.9: Kunis said Meg is funny.
  Fact 0.10: Kunis said Meg is like the middle child.
  Fact 0.11: Kunis said Meg is constantly in the state of being an awkward 14-year-old.
  Fact 0.12: Kunis said this happens when you are going through puberty and so on.
  Fact 0.13: Kunis said Meg is in a perpetual mode of humiliation.
  Fact 0.14: Kunis said being Meg is fun.
Sentence 1: Meg Griffin Family Guy character First appearance 1998 Pilot Pitch of Family Guy (Early version) ``Death Has a Shadow ''(Official version) Created by Seth MacFarlane Voiced by Lacey Chabert (1999 -- 2000, 2011, 2012) Mila Kunis (1999 -- present) Tara Strong (singing voice) Information Occupation High school student Family Peter Griffin (father) Lois Griffin (mother) Chris Griffin (brother) Stewie Griffin (brother) Brian Griffin (dog) Spouse (s) Dr. Michael Milano (ex-fiancé) Nationality American
  Fact 1.0: Meg Griffin is a Family Guy character.
  Fact 1.1: Meg Griffin first appeared in 1998 in the Pilot Pitch of Family Guy (Early version).
  Fact 1.2: Meg Griffin first appeared in Death Has a Shadow (Official version).
  Fact 1.3: Meg Griffin was created by Seth MacFarlane.
  Fact 1.4: Lacey Chabert voiced Meg Griffin in 1999-2000, 2011, and 2012.
  Fact 1.5: Mila Kunis has voiced Meg Griffin from 1999 to the present.
  Fact 1.6: Tara Strong provided the singing voice for Meg Griffin.
  Fact 1.7: Meg Griffin's occupation is high school student.
  Fact 1.8: Meg Griffin's father is Peter Griffin.
  Fact 1.9: Meg Griffin's mother is Lois Griffin.
  Fact 1.10: Meg Griffin's brothers are Chris Griffin and Stewie Griffin.
  Fact 1.11: Meg Griffin's dog is Brian Griffin.
  Fact 1.12: Meg Griffin's ex-fiance is Dr. Michael Milano.
  Fact 1.13: Meg Griffin's nationality is American.

Retrieved items:
<item 1>
The Cleveland Show
Jason Sudeikis plays Holt Richter, one of Cleveland's drinking buddies with a short stature, and Terry Kimple, one of Cleveland's longtime friends who now works
with him at Waterman Cable. Sudeikis originally began as a recurring cast member, but starting with the episode ``Harder, Better, Faster, Browner '', he was
promoted to a series regular.
</item 1>

<item 2>
List of Family Guy cast members
Mila Kunis voices Meg Griffin. Kunis won the role after auditions and a slight rewrite of the character, in part due to her performance on That '70s Show.
MacFarlane called Kunis back after her first audition, instructing her to speak slower, and then told her to come back another time and enunciate more. Once she
claimed that she had it under control, MacFarlane hired her. Kunis described her character as ``the scapegoat ''. She further explained,`` Meg gets picked on a
lot. But it's funny. It's like the middle child. She is constantly in the state of being an awkward 14 - year - old, when you're kind of going through puberty
and what - not. She's just in a perpetual mode of humiliation. And it's fun.''
</item 2>

<item 3>
Meg Griffin
Meg debuted on television when Family Guy debuted on Fox on January 31, 1999, with the episode ``Death Has a Shadow ''. Originally voiced by Lacey Chabert
during the first season, she has been voiced by Mila Kunis since season 2, although Chabert returned to voice Meg in`` Yug Ylimaf'' and ``Back to the Pilot ''.
</item 3>

<item 4>
Meg Griffin
Meg made her first appearance on television when Family Guy debuted on Fox on January 31, 1999, with the episode ``Death Has a Shadow ''. Originally voiced by
Lacey Chabert during the first season, she has been voiced by Mila Kunis since season 2, although Chabert returned to voice Meg in Yug Ylimaf and Back to the
Pilot.
</item 4>

<item 5>
The Cleveland Show
Sanaa Lathan voices Donna Tubbs, the wife of Cleveland, stepmother of Cleveland Brown Jr., and mother of Roberta and Rallo Tubbs. In developing the character,
Lathan said that the producers ``wanted her to be educated, but to have some edge. ''Prior to voicing Donna, Lathan had only one other voice credit in a
relatively low - budget film entitled The Golden Blaze. In addition to the show, she also primarily worked as an actress in such films as Alien vs. Predator,
Love & Basketball and The Family That Preys.
</item 5>

<item 6>
List of The Cleveland Show characters
Various flashbacks give conflicting histories of his speech patterns. He is shown as a more sexual, stupid, and violent character in his new form than he was
originally.
</item 6>

<item 7>
List of The Cleveland Show characters
Cleveland Brown (voiced by Mike Henry) is the protagonist of the series. He is a heavy - set African - American male who is very polite to everyone and has a
unique laugh. He was formerly one of Peter Griffin's best friends in Family Guy and also owned and ran a deli. In ``Pilot ''he moves to the town of Stoolbend,
Virginia to show his son where he grew up (even though Cleveland was in love with Donna but they were only friends and she did not know it). Eventually
re-sparking his relationship with her, they get married and he and his son move in with her and her two children. Cleveland is usually depicted as exceedingly
gentle and patient, and it is only on rare occasions that he has been known to lose his temper and resort to violence. However, Cleveland gets visibly annoyed
with racist behavior, which sometimes is justified. He often acts as the voice of caution when other characters hatch harebrained schemes. Cleveland's speech is
slow and almost elongated in Family Guy, but in The Cleveland Show his voice has a wide variety. Various flashbacks give conflicting histories of his speech
patterns.
</item 7>

<item 8>
The Cleveland Show
Reagan Gomez - Preston plays Roberta Tubbs, the stepdaughter of Cleveland. Gomez has stated that she uses her own voice to portray Roberta, and that she herself
gets mistaken for a fifteen - year - old over the phone ``all the time. ''Before Gomez was cast as Roberta, Nia Long (who co-starred with Lathan in The Best Man
franchise) provided the character's voice during the first thirteen episodes. According to Long, she was replaced because producers decided they wanted an
actress with a younger - sounding voice, given that the character is a teenager.
</item 8>

<item 9>
Meg Griffin
Meg Griffin Family Guy character First appearance 1998 Pilot Pitch of Family Guy (Early version) ``Death Has a Shadow ''(Official version) Created by Seth
MacFarlane Voiced by Lacey Chabert (1999 -- 2000, 2011, 2012) Mila Kunis (1999 -- present) Tara Strong (singing voice) Information Occupation High school
student Family Peter Griffin (father) Lois Griffin (mother) Chris Griffin (brother) Stewie Griffin (brother) Brian Griffin (dog) Spouse (s) Dr. Michael Milano
(ex-fiancé) Nationality American
</item 9>

<item 10>
Cleveland Brown
In the earlier seasons of Family Guy, Cleveland frequently appeared alongside his wife Loretta Brown (voiced by Alex Borstein), until their divorce was
portrayed in the Family Guy season 4 episode ``The Cleveland -- Loretta Quagmire ''. The pilot episode of The Cleveland Show depicts Cleveland's farewell to the
familiar characters and settings of Family Guy. The Cleveland Show establishes its setting of Stoolbend, Virginia as Cleveland's childhood home town, and
introduces a new family and set of characters supporting Cleveland as lead. Following The Cleveland Show's cancellation in 2013, Cleveland returned to Family
Guy.
</item 10>
=== END ITEM id=52e9364a3e8ed104 ===
