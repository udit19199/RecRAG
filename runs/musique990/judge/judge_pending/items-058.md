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

This file has 4 items.

=== ITEM id=612970a1e1d87867 ===
Gold sentences and facts:
Sentence 0: The titular character Jason Bourne does not appear in The Bourne Legacy, because actor Matt Damon chose not to return for the fourth film, due to Paul Greengrass not directing. Bourne is shown in pictures and mentioned by name several times throughout the film. Tony Gilroy, co-screenwriter of the first three films, sought to continue the story of the film series without changing its key events, and parts of The Bourne Legacy take place at the same time as the previous film, The Bourne Ultimatum (2007).
  Fact 0.0: The titular character Jason Bourne does not appear in The Bourne Legacy.
  Fact 0.1: Actor Matt Damon chose not to return for the fourth film.
  Fact 0.2: Matt Damon chose not to return for the fourth film because Paul Greengrass was not directing.
  Fact 0.3: Jason Bourne is shown in pictures in The Bourne Legacy.
  Fact 0.4: Jason Bourne is mentioned by name several times throughout The Bourne Legacy.
  Fact 0.5: Tony Gilroy was co-screenwriter of the first three films.
  Fact 0.6: Tony Gilroy sought to continue the story of the film series without changing its key events.
  Fact 0.7: Parts of The Bourne Legacy take place at the same time as the previous film, The Bourne Ultimatum (2007).
Sentence 1: The Bourne Ultimatum is the third Jason Bourne novel written by Robert Ludlum and a sequel to "The Bourne Supremacy" (1986). First published in 1990, it was the last Bourne novel to be written by Ludlum himself. Eric Van Lustbader wrote a sequel titled "The Bourne Legacy" fourteen years later.
  Fact 1.0: The Bourne Ultimatum is the third Jason Bourne novel written by Robert Ludlum.
  Fact 1.1: The Bourne Ultimatum is a sequel to 'The Bourne Supremacy' (1986).
  Fact 1.2: The Bourne Ultimatum was first published in 1990.
  Fact 1.3: The Bourne Ultimatum was the last Bourne novel to be written by Ludlum himself.
  Fact 1.4: Eric Van Lustbader wrote a sequel titled 'The Bourne Legacy' fourteen years later.

Retrieved items:
<item 1>
Patrick Bergin
Patrick Connolly Bergin (born 4 February 1951) is an Irish actor perhaps best known for his leading role opposite Julia Roberts in Sleeping with the Enemy
(1991) and for playing the villainous Aidan Maguire in the BBC soap EastEnders (2017 -- present).
</item 1>

<item 2>
The Bourne Supremacy
The Bourne Supremacy is the second Jason Bourne novel written by Robert Ludlum, first published in 1986. It is the sequel to Ludlum's bestseller "The Bourne
Identity" (1980) and precedes Ludlum's final Bourne novel, "The Bourne Ultimatum" (1990).
</item 2>

<item 3>
Bourne (film series)
Producer Frank Marshall said Universal Pictures is hoping to plan a sequel to Jason Bourne, making it the sixth Bourne film. He also stated that a sequel to The
Bourne Legacy featuring Renner's Cross is unlikely although he did not explicitly rule it out. However, in March 2017, Matt Damon cast doubt upon a sequel,
hinting that people ``might be done ''with the character.
</item 3>

<item 4>
The Bourne Ultimatum
The Bourne Ultimatum is the third Jason Bourne novel written by Robert Ludlum and a sequel to "The Bourne Supremacy" (1986). First published in 1990, it was the
last Bourne novel to be written by Ludlum himself. Eric Van Lustbader wrote a sequel titled "The Bourne Legacy" fourteen years later.
</item 4>

<item 5>
Adewale Akinnuoye-Agbaje
Adewale Akinnuoye - Agbaje (/ ˌædeɪˈwɑːleɪ ˌækɪˈnuː. eɪ ɑː ɡˈbɑːdʒeɪ /; born 22 August 1967) is an English actor and former fashion model. He is best known for
his roles as Lock - Nah in The Mummy Returns, Nykwana Wombosi in The Bourne Identity, Mr. Eko on Lost, and Simon Adebisi on Oz. His more recent roles include
Malko in the fifth season of the HBO series Game of Thrones, providing the voice to the title character on the animated series Major Lazer, Dave Duerson in the
NFL biopic drama Concussion, and Killer Croc in Suicide Squad.
</item 5>

<item 6>
The Bourne Sanction
The Bourne Sanction is the title for the novel by Eric Van Lustbader and the sixth novel in the Jason Bourne series created by Robert Ludlum. It was released on
July 29, 2008. It is Lustbader's third Bourne novel, following "The Bourne Betrayal" that was published in 2007.
</item 6>

<item 7>
The Fate of the Furious
Tego Calderón and Don Omar reprise their roles from previous films as Tego Leo and Rico Santos, former members of Dom's team from the Dominican Republic and Rio
de Janeiro, respectively. Luke Evans reprises his role from Fast & Furious 6 (2013) as Owen Shaw, Deckard's younger brother and a former Special Air Service
(SAS) soldier who formerly opposed Dom's team in Europe, and who helps his brother in rescuing Dom's son. Kristofer Hivju appears as Connor Rhodes, Cipher's
enforcer and right - hand man. Helen Mirren makes an uncredited cameo appearance as Magdalene Shaw, the mother of Deckard and Owen Shaw.
</item 7>

<item 8>
Bourne (film series)
Film U.S. release date Director Screenwriter (s) Story by Producer (s) The Bourne Identity June 14, 2002 (2002 - 06 - 14) Doug Liman Tony Gilroy and William
Blake Herron Doug Liman, Patrick Crowley and Richard N. Gladstein The Bourne Supremacy July 23, 2004 (2004 - 07 - 23) Paul Greengrass Tony Gilroy Frank
Marshall, Patrick Crowley and Paul L. Sandberg The Bourne Ultimatum August 3, 2007 (2007 - 08 - 03) Tony Gilroy, Scott Z. Burns and George Nolfi Tony Gilroy The
Bourne Legacy August 10, 2012 (2012 - 08 - 10) Tony Gilroy Tony Gilroy and Dan Gilroy Frank Marshall, Patrick Crowley, Jeffrey M. Weiner and Ben Smith Jason
Bourne July 29, 2016 (2016 - 07 - 29) Paul Greengrass Paul Greengrass and Christopher Rouse Matt Damon, Paul Greengrass, Gregory Goodman, Frank Marshall,
Jeffrey M. Weiner and Ben Smith
</item 8>

<item 9>
The Bourne Deception
The Bourne Deception is the title for the novel by Eric Van Lustbader and the seventh novel in the Jason Bourne series created by Robert Ludlum. It was released
on June 9, 2009. It is Lustbader's fourth Bourne novel, following "The Bourne Sanction," which was published in 2008.
</item 9>

<item 10>
The Bourne Legacy (film)
The Bourne Legacy is a 2012 American action thriller film directed by Tony Gilroy, and is the fourth installment in the series of films adapted from the Jason
Bourne novels originated by Robert Ludlum and continued by Eric Van Lustbader, being preceded by The Bourne Identity (2002), The Bourne Supremacy (2004), and
The Bourne Ultimatum (2007). Although this film has the same title as Van Lustbader's first Bourne novel, The Bourne Legacy, the actual screenplay bears little
resemblance to the novel. Unlike the novel, which features Jason Bourne as the principal character, the film centers on black ops agent Aaron Cross (played by
Jeremy Renner), an original character. In addition to Renner, the film stars Rachel Weisz and Edward Norton.
</item 10>

<item 11>
The Bourne Legacy (film)
The Bourne Legacy is a 2012 American action thriller film directed by Tony Gilroy, and is the fourth installment in the series of films adapted from the "Jason
Bourne" novels originated by Robert Ludlum and continued by Eric Van Lustbader, being preceded by "The Bourne Identity" (2002), "The Bourne Supremacy" (2004),
and "The Bourne Ultimatum" (2007). Although this film has the same title as Van Lustbader's first "Bourne" novel, "The Bourne Legacy", the actual screenplay
bears little resemblance to the novel. Unlike the novel, which features Jason Bourne as the principal character, the film centers on black ops agent Aaron Cross
(played by Jeremy Renner), an original character. In addition to Renner, the film stars Rachel Weisz and Edward Norton.
</item 11>

<item 12>
David Krumholtz
David Krumholtz (born May 15, 1978) is an American actor. He played Charlie Eppes in the CBS drama series Numb3rs. He also played Seth Goldstein in the Harold &
Kumar film series and Bernard the Elf in the Santa Clause film series.
</item 12>

<item 13>
The Bourne Betrayal
The Bourne Betrayal is the title for the novel by Eric Van Lustbader and the fifth novel in the Jason Bourne series created by Robert Ludlum. It was published
in June 2007. It is Lustbader's second Bourne novel, following "The Bourne Legacy" that was published in 2004. Lustbader has written a sequel to "The Bourne
Betrayal" titled "The Bourne Sanction".
</item 13>

<item 14>
13 Hours: The Secret Soldiers of Benghazi
On January 14, 2015, John Krasinski was cast in the film, to play one of the lead roles, a former US Navy SEAL. On February 3, Pablo Schreiber also signed on to
star in the film, playing Kris "Tanto" Paronto, one of the six-man security team. On February 6, James Badge Dale was set to star, as the leader of the security
team. Max Martini was cast as another member of the security team on February 17, 2015. David Denman signed on to star in the film on March 3, 2015, playing
Boon, an elite sniper. On March 5, 2015, THR reported that Dominic Fumusa also signed on, to play John "Tig" Tiegen, one of the members of the security team,
who is also a former Marine with weapons expertise. Freddie Stroma was added to the cast on March 17, 2015 to play the role of an undercover CIA officer in
Libya. On May 7, 2015, Toby Stephens was set to play Glen "Bub" Doherty, another of the security team members.
</item 14>

<item 15>
Deepwater Horizon (film)
On August 19, 2014, casting began, with actor Mark Wahlberg added in the lead role of the film. Wahlberg plays Mike Williams, a real - life electronics
technician on the Deepwater Horizon oil rig. On March 18, 2015, Gina Rodriguez was set to play a woman named Andrea Fleytas, who was on the bridge on board the
Deepwater Horizon at the time of the blowout, and frantically tried to contact the Coast Guard. On April 10, 2015, Deadline reported that Dylan O'Brien was in
talks to play Caleb Holloway. Kurt Russell joined the film on the same day O'Brien was in talks. Soon after, John Malkovich was confirmed cast, as a BP
representative who fatally underestimates the dangers of working on the rig. Kate Hudson was announced as a cast member in May, 2015, and playing the wife of
Wahlberg's character; her role will be her first on - screen pairing with Russell, her stepfather, although they shared no dialogue in the film.
</item 15>

<item 16>
Karl Urban
Karl - Heinz Urban (born 7 June 1972) is a New Zealand actor. He has played Julius Caesar and Cupid in Xena: Warrior Princess and Hercules: The Legendary
Journeys, Éomer in the second and third installments of Peter Jackson's The Lord of the Rings trilogy, Munder in Ghost Ship, Kirill in The Bourne Supremacy,
Black Hat in Priest, John Grimm in Doom, William Cooper in Red, Gavin in Pete's Dragon, Vincent in The Loft, Vaako in the second and third installments of the
Riddick film series, Dr. Leonard ``Bones ''McCoy in Star Trek, Star Trek Into Darkness and Star Trek Beyond, and Judge Dredd in Dredd. He won acclaim for his
performances in New Zealand films The Price of Milk and Out of the Blue. He also played the main character John Kennex in the short - lived television series
Almost Human. He plays Skurge in the 2017 Marvel Studios film Thor: Ragnarok.
</item 16>

<item 17>
The Bourne Legacy (film)
The titular character Jason Bourne does not appear in The Bourne Legacy, because actor Matt Damon chose not to return for the fourth film, due to Paul
Greengrass not directing. Bourne is shown in pictures and mentioned by name several times throughout the film. Tony Gilroy, co-screenwriter of the first three
films, sought to continue the story of the film series without changing its key events, and parts of The Bourne Legacy take place at the same time as the
previous film, The Bourne Ultimatum (2007).
</item 17>

<item 18>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 18>

<item 19>
Gary Oldman
In 2004, Oldman returned to prominence when he landed a significant role in the Harry Potter film series, playing Harry Potter's godfather Sirius Black. The
following year, he starred as James Gordon in Christopher Nolan's commercially and critically successful Batman Begins, a role that he reprised in the even more
successful sequel The Dark Knight (2008) and once more in the conclusion, The Dark Knight Rises (2012). Prominent film critic Mark Kermode, in reviewing The
Dark Knight, downplayed claims that Heath Ledger's Joker was the highlight of the film, saying, ``the best performance in the film, by a mile, is Gary
Oldman's... it would be lovely to see him get a (n Academy Award) nomination because actually, he's the guy who gets kind of overlooked in all of this. ''Oldman
co-starred with Jim Carrey in the 2009 version of A Christmas Carol in which Oldman played three roles. He had a starring role in David Goyer's supernatural
thriller The Unborn, released in 2009. In 2010, Oldman co-starred with Denzel Washington in The Book of Eli.
</item 19>

<item 20>
The Bourne Ultimatum (film)
The Bourne Ultimatum is a 2007 action spy film directed by Paul Greengrass loosely based on the novel of the same name by Robert Ludlum.  The screenplay was
written by Tony Gilroy, Scott Z. Burns and George Nolfi and based on a screen story of the novel by Gilroy.  The Bourne Ultimatum is the third in the Jason
Bourne film series, being preceded by The Bourne Identity (2002) and The Bourne Supremacy (2004). The fourth film, The Bourne Legacy, was released in August
2012, without the involvement of Damon, and the fifth film (a direct sequel to Ultimatum), Jason Bourne, was released in July 2016.
</item 20>
=== END ITEM id=612970a1e1d87867 ===

=== ITEM id=66d8cc69f593d9e5 ===
Gold sentences and facts:
Sentence 0: The character was played by Claudia Wells in Back to the Future. However, Wells was not available to film the sequels for personal reasons, and the role was recast to Elisabeth Shue although Wells reprised her role as Jennifer in Back to the Future: The Game as a punk rock version of her character. Consequently, the opening scene of Back to the Future Part II was re-shot with Shue taking Wells' place, rather than using the ending of Back to the Future. In the spin - off Back to the Future: the Animated Series, Jennifer was voiced by Cathy Cavadini.
  Fact 0.0: The character Jennifer was played by Claudia Wells in Back to the Future.
  Fact 0.1: Claudia Wells was not available to film the sequels for personal reasons.
  Fact 0.2: The role of Jennifer was recast to Elisabeth Shue for the sequels.
  Fact 0.3: Claudia Wells reprised her role as Jennifer in Back to the Future: The Game as a punk rock version of her character.
  Fact 0.4: The opening scene of Back to the Future Part II was re-shot with Elisabeth Shue taking Claudia Wells' place.
  Fact 0.5: The opening scene of Back to the Future Part II was re-shot rather than using the ending of Back to the Future.
  Fact 0.6: In the spin-off Back to the Future: The Animated Series, Jennifer was voiced by Cathy Cavadini.
Sentence 1: Marty (Jr.) and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
  Fact 1.0: Marty McFly Jr. is the future fraternal twin son of Marty McFly and Jennifer Parker in Part II.
  Fact 1.1: Marlene McFly is the future fraternal twin daughter of Marty McFly and Jennifer Parker in Part II.
  Fact 1.2: Marty McFly Jr. is portrayed by Michael J. Fox.
  Fact 1.3: Marlene McFly is portrayed by Michael J. Fox.

Retrieved items:
<item 1>
DeLorean time machine
The DeLorean time machine is a fictional automobile - based time travel device featured in the Back to the Future franchise. In the feature film series, Dr.
Emmett Brown builds a time machine based on a DeLorean DMC - 12 car, to gain insights into history and the future. Instead, he ends up using it to travel over
130 years of Hill Valley history (from 1885 to 2015) with Marty McFly to change the past for the better and to undo the negative effects of time travel. One of
the cars used in filming is on display at Universal Studios Hollywood.
</item 1>

<item 2>
Back to the Future (soundtrack)
Back to the Future: Music from the Motion Picture Soundtrack is the soundtrack album to the film of the same name. It was released on July 8, 1985 by MCA
Records. The album included two tracks culled from Alan Silvestri's compositions for the film, two tracks from Huey Lewis and the News, two songs played by the
fictional band Marvin Berry and The Starlighters, one played by Marty McFly and The Starlighters, and two pop songs that are only very briefly heard in the
background of the film.
</item 2>

<item 3>
List of Back to the Future characters
The character was played by Claudia Wells in Back to the Future. However, Wells was not available to film the sequels for personal reasons, and the role was
recast to Elisabeth Shue although Wells reprised her role as Jennifer in Back to the Future: The Game as a punk rock version of her character. Consequently, the
opening scene of Back to the Future Part II was re-shot with Shue taking Wells' place, rather than using the ending of Back to the Future. In the spin - off
Back to the Future: the Animated Series, Jennifer was voiced by Cathy Cavadini.
</item 3>

<item 4>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 4>

<item 5>
List of Back to the Future characters
Marty Jr. and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
</item 5>

<item 6>
Back to the Future Part II
Back to the Future Part II is a 1989 American science fiction film directed by Robert Zemeckis and written by Bob Gale. It is the sequel to the 1985 film Back
to the Future and the second installment in the Back to the Future trilogy. The film stars Michael J. Fox, Christopher Lloyd, Thomas F. Wilson, and Lea
Thompson. In the plot, Marty McFly (Fox) and his friend Dr. Emmett ``Doc ''Brown (Lloyd) travel to 2015, where bully Biff Tannen (Wilson) steals Doc's DeLorean
time machine and uses it to alter history for the worse.
</item 6>

<item 7>
Back to the Future (franchise)
The "Back to the Future" franchise is an American science fiction–adventure comedy film series written and directed by Robert Zemeckis, produced by Bob Gale and
Neil Canton for Steven Spielberg's Amblin Entertainment, and distributed by Universal Pictures. The franchise follows the adventures of a high school student,
Marty McFly (Michael J. Fox), and an eccentric scientist, Dr. Emmett L. Brown (Christopher Lloyd), as they use a DeLorean time machine to time travel to
different periods in the history of Hill Valley, California.
</item 7>

<item 8>
Claudia Wells
Claudia Grace Wells (born July 5, 1966) is an American actress best known for her role as Jennifer Parker in the film Back to the Future (1985).
</item 8>

<item 9>
List of Back to the Future characters
Marty (Jr.) and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
</item 9>

<item 10>
Back to the Future Part II
On October 26, 1985, Dr. Emmett Brown arrives in his flying time machine and persuades Marty McFly and his girlfriend, Jennifer Parker, to come back to the
future with him to help their future children. Biff Tannen witnesses their departure. They arrive on October 21, 2015, where Doc electronically knocks out
Jennifer and leaves her asleep in an alley, explaining that she should not have too much knowledge of future events. He has Marty pose as his own son and
lookalike Marty Jr. to refuse an offer to participate in a robbery with Biff's grandson Griff, thus saving both of Marty's children from prison.
</item 10>

<item 11>
DeLorean time machine
The DeLorean time machine is a fictional automobile - based time travel device featured in the Back to the Future franchise. In the feature film series, Dr.
Emmett Brown builds a time machine based on a DeLorean DMC - 12 car, to gain insights into history and the future. Instead, he ends up using it to travel over
130 years of Hill Valley history (from 1885 to 2015) with Marty McFly to change the past for the better and to undo the negative effects of time travel. One of
the cars used in filming is on display at Universal Studios Hollywood and the official Back to the Future DeLorean can be viewed at the Petersen Automotive
Museum.
</item 11>

<item 12>
Marty McFly
Martin Seamus ``Marty ''McFly is a fictional character and the main protagonist of the Back to the Future trilogy. He is portrayed by actor Michael J. Fox.
Marty also appears in the animated series, where he was voiced by David Kaufman. In the videogame by Telltale Games, he is voiced by A.J. Locascio; in addition,
Fox voiced Marty's future counterparts at the end of the game. In 2008, Marty McFly was selected by Empire magazine as the 12th Greatest Movie Character of All
Time.
</item 12>

<item 13>
List of Back to the Future characters
George Douglas McFly (portrayed by Crispin Glover in Back to the Future and by Jeffrey Weissman in Back to the Future Part II and Back to the Future Part III
and voiced by Michael X. Sommers in Back to the Future: The Game) is the father of Marty, Linda and Dave from the union with his wife Lorraine Baines McFly.
Although he is one of the main characters in the first movie, George only makes cameos in Back to the Future Part II and Back to the Future Part III.
</item 13>

<item 14>
Elisabeth Shue
Elisabeth Judson Shue (born October 6, 1963) is an American actress, known for her roles in the films The Karate Kid (1984), Adventures in Babysitting (1987),
Cocktail (1988), Back to the Future Part II (1989), Back to the Future Part III (1990), Soapdish (1991), Leaving Las Vegas (1995), The Saint (1997), and Hollow
Man (2000). She has won several acting awards and has been nominated for an Academy Award, a Golden Globe and a BAFTA. She starred as Julie Finlay in the CBS
police drama CSI: Crime Scene Investigation from 2012 to 2015.
</item 14>

<item 15>
Back to the Future
Back to the Future was released on July 3, 1985 and it grossed over $381 million worldwide, becoming the highest - grossing film of 1985. It won the Hugo Award
for Best Dramatic Presentation, the Saturn Award for Best Science Fiction Film, and the Academy Award for Best Sound Effects Editing. It received three Academy
Award nominations, five BAFTA nominations, and four Golden Globe nominations, including Best Motion Picture (Musical or Comedy). In 2007, the Library of
Congress selected it for preservation in the National Film Registry, and in June 2008 the American Film Institute's special AFI's 10 Top 10 designated it the
10th - best science fiction film. The film began a franchise including two sequels, Back to the Future Part II (1989) and Back to the Future Part III (1990), an
animated series, theme park ride, and several video games.
</item 15>

<item 16>
Back to the Future
Back to the Future is a 1985 American science - fiction adventure comedy film directed by Robert Zemeckis and written by Zemeckis and Bob Gale. It stars Michael
J. Fox as teenager Marty McFly, who is sent back in time to 1955, where he meets his future parents in high school and accidentally becomes his mother's
romantic interest. Christopher Lloyd portrays the eccentric scientist Dr. Emmett ``Doc ''Brown, Marty's friend who helps him repair the damage to history by
helping Marty cause his parents to fall in love. Marty and Doc must also find a way to return Marty to 1985.
</item 16>

<item 17>
Back to the Future Part II
Back to the Future Part II is a 1989 American science - fiction adventure comedy film directed by Robert Zemeckis and written by Bob Gale. It is the sequel to
the 1985 film Back to the Future and the second installment in the Back to the Future trilogy. The film stars Michael J. Fox, Christopher Lloyd, Thomas F.
Wilson, and Lea Thompson and continues immediately following the original film. After repairing the damage to history done by his previous time travel
adventures, Marty McFly (Fox) and his friend Dr. Emmett ``Doc ''Brown (Lloyd) travel to 2015 to prevent McFly's future son from ending up imprisoned. However,
their presence allows Biff Tannen (Wilson) to steal Doc's DeLorean time machine and travel to 1955, where he alters history by making his younger self wealthy.
</item 17>

<item 18>
Journey 2: The Mysterious Island
Vanessa Hudgens as Kailani Laguatan Gabato's daughter whom Sean falls in love with and who is part of the father - daughter tour guide team.
</item 18>

<item 19>
DMC DeLorean
Several special - edition DMC - 12 cars have been produced over the years, and the car is most notably featured as the time machine in the Back to the Future
film trilogy. Six DeLorean chassis were used during the production, along with one manufactured out of fiberglass for scenes where a full - size DeLorean was
needed to ``fly ''on - screen; only three of the cars still exist, with one that was destroyed at the end of Back to the Future Part III, two additional were
abandoned, and the fiberglass replica was scrapped. Universal Studios owns two of the remaining cars, occasionally putting them on display or using them for
other productions, and the last resides in a private collection after having been extensively restored. Beginning April 20, 2016, the official Back to the
Future DeLorean can be viewed at the Petersen Automotive Museum.
</item 19>

<item 20>
Marty McFly
Marty McFly is the youngest of three children of George McFly and Lorraine Baines-McFly. He has a brother, Dave McFly, and a sister, Linda McFly. In addition,
he has an uncle, Joey, who is serving a prison sentence in 1985 and is denied parole.
</item 20>
=== END ITEM id=66d8cc69f593d9e5 ===

=== ITEM id=1f703769c9caa263 ===
Gold sentences and facts:
Sentence 0: The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor (r. 1435–1449) addressed to the Karmapa in 1445, written after the latter's agent had brought holy relics to the Ming court. Zhengtong had the following message delivered to the Great Treasure Prince of Dharma, the Karmapa:
  Fact 0.0: The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor.
  Fact 0.1: The Zhengtong Emperor reigned from 1435 to 1449.
  Fact 0.2: The edict was addressed to the Karmapa in 1445.
  Fact 0.3: The edict was written after the Karmapa's agent had brought holy relics to the Ming court.
  Fact 0.4: The Zhengtong Emperor had a message delivered to the Great Treasure Prince of Dharma, the Karmapa.
Sentence 1: There are two major sports centers in Nanjing, Wutaishan Sports Center and Nanjing Olympic Sports Center. Both of these two are comprehensive sports centers, including stadium, gymnasium, natatorium, tennis court, etc. Wutaishan Sports Center was established in 1952 and it was one of the oldest and most advanced stadiums in early time of People's Republic of China.
  Fact 1.0: There are two major sports centers in Nanjing: Wutaishan Sports Center and Nanjing Olympic Sports Center.
  Fact 1.1: Both Wutaishan Sports Center and Nanjing Olympic Sports Center are comprehensive sports centers.
  Fact 1.2: Both sports centers include a stadium, gymnasium, natatorium, tennis court, and other facilities.
  Fact 1.3: Wutaishan Sports Center was established in 1952.
  Fact 1.4: Wutaishan Sports Center was one of the oldest and most advanced stadiums in the early time of the People's Republic of China.
Sentence 2: During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions from him.
  Fact 2.0: Deshin Shekpa travelled beginning in 1403.
  Fact 2.1: Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing.
  Fact 2.2: The visit to Nanjing was to take place by April 10, 1407.
  Fact 2.3: Norbu writes that the Yongle Emperor followed the tradition of Mongol emperors and their reverence for the Sakya lamas.
  Fact 2.4: Norbu writes that the Yongle Emperor showed an enormous amount of deference towards Deshin Shekpa.
  Fact 2.5: The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa.
  Fact 2.6: The Yongle Emperor did not require the Karmapa to kowtow like a tributary vassal.
  Fact 2.7: According to Karma Thinley, the emperor gave the Karmapa the place of honor at his left.
  Fact 2.8: According to Karma Thinley, the emperor gave the Karmapa a throne higher than the emperor's own.
  Fact 2.9: Rossabi and others describe a similar arrangement made by Kublai Khan and the Sakya Phagpa lama.
  Fact 2.10: Rossabi and others write that Kublai would 'sit on a lower platform than the Tibetan cleric' when receiving religious instructions from Phagpa.

Retrieved items:
<item 1>
Sport
Artifacts and structures suggest sport in China as early as 2000 BC. Gymnastics appears to have been popular in China's ancient past. Monuments to the Pharaohs
indicate that a number of sports, including swimming and fishing, were well-developed and regulated several thousands of years ago in ancient Egypt. Other
Egyptian sports included javelin throwing, high jump, and wrestling. Ancient Persian sports such as the traditional Iranian martial art of Zourkhaneh had a
close connection to warfare skills. Among other sports that originated in ancient Persia are polo and jousting.
</item 1>

<item 2>
Nanjing
The Xinhai Revolution led to the founding of the Republic of China in January 1912 with Sun Yat-sen as the first provisional president and Nanking was selected
as its new capital. However, the Qing Empire controlled large regions to the north, so revolutionaries asked Yuan Shikai to replace Sun as president in exchange
for the abdication of Puyi, the Last Emperor. Yuan demanded the capital be Beijing (closer to his power base).
</item 2>

<item 3>
Nanjing
Since then, the city experienced destruction and renewal many times.[citation needed] The area was successively part of Kuaiji, Zhang and Danyang prefectures in
Qin and Han dynasty, and part of Yangzhou region which was established as the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in
Han dynasty (106 BC). Nanjing was later the capital city of Danyang Prefecture, and had been the capital city of Yangzhou for about 400 years from late Han to
early Tang.
</item 3>

<item 4>
Hong Liangji
Hong Liangji (, 1746–1809), courtesy names Junzhi (君直) and Zhicun (稚存), was a Chinese scholar, statesman, political theorist, and philosopher. He was most
famous for his critical essay to the Jiaqing Emperor, which resulted in his banishment to Yili in Xinjiang. In modern times, he is best remembered for his essay
"Zhi Ping Pian" (, "On Governance and Well-being of the Empire") on population growth and its sociopolitical consequence, in which he raised many of the same
issues that were raised by Malthus writing during the same period in England.
</item 4>

<item 5>
History of Beijing
The city of Beijing has a long and rich history that dates back over 3,000 years. Prior to the unification of China by the First Emperor in 221 BC, Beijing had
been for centuries the capital of the ancient states of Ji and Yan. During the first millennia of imperial rule, Beijing was a provincial city in northern
China. Its stature grew in the 10th to the 13th centuries when the nomadic Khitan and forest - dwelling Jurchen peoples from beyond the Great Wall expanded
southward and made the city a capital of their dynasties, the Liao and Jin. When Kublai Khan made Dadu the capital of the Mongol - led Yuan dynasty (1279 --
1368), all of China was ruled from Beijing for the first time.
</item 5>

<item 6>
Gao Wei
In 565, with astrological signs indicating that the imperial position should be changed, Emperor Wucheng's favored officials He Shikai and Zu Ting, wanting to
ingratiate themselves with Empress Hu and Gao Wei as well, suggested that Emperor Wucheng avoid the ill fortune by passing the throne to Gao Wei. Emperor
Wucheng agreed, and Gao Wei, at age eight, became emperor, although Emperor Wucheng, carrying the title of "Taishang Huang" (retired emperor), retained the
actual powers. Emperor Wucheng created Gao Wei's wife Crown Princess Hulü empress.
</item 6>

<item 7>
Sino-Tibetan relations during the Ming dynasty
According to Chen, the Ming officer of Hezhou (modern day Linxia) informed the Hongwu Emperor that the general situation in Dbus and Gtsang "was under control,"
and so he suggested to the emperor that he offer the second Phagmodru ruler, Jamyang Shakya Gyaltsen, an official title. According to the Records of the
Founding Emperor, the Hongwu Emperor issued an edict granting the title "Initiation State Master" to Sagya Gyaincain, while the latter sent envoys to the Ming
court to hand over his jade seal of authority along with tribute of colored silk and satin, statues of the Buddha, Buddhist scriptures, and sarira.
</item 7>

<item 8>
Sino-Tibetan relations during the Ming dynasty
Wang and Nyima state that after the official title "Education Minister" was granted to Tai Situ Changchub Gyaltsen (1302–1364) by the Yuan court, this title
appeared frequently with his name in various Tibetan texts, while his Tibetan title "Degsi" (sic properly sde-srid or desi) is seldom mentioned. Wang and Nyima
take this to mean that "even in the later period of the Yuan dynasty, the Yuan imperial court and the Phagmodrupa Dynasty maintained a Central-local government
relation." The Tai Situpa is even supposed to have written in his will: "In the past I received loving care from the emperor in the east. If the emperor
continues to care for us, please follow his edicts and the imperial envoy should be well received."
</item 8>

<item 9>
History of science
Seismology: To better prepare for calamities, Zhang Heng invented a seismometer in 132 CE which provided instant alert to authorities in the capital Luoyang
that an earthquake had occurred in a location indicated by a specific cardinal or ordinal direction. Although no tremors could be felt in the capital when Zhang
told the court that an earthquake had just occurred in the northwest, a message came soon afterwards that an earthquake had indeed struck 400 km (248 mi) to 500
km (310 mi) northwest of Luoyang (in what is now modern Gansu). Zhang called his device the 'instrument for measuring the seasonal winds and the movements of
the Earth' (Houfeng didong yi 候风地动仪), so-named because he and others thought that earthquakes were most likely caused by the enormous compression of trapped
air. See Zhang's seismometer for further details.
</item 9>

<item 10>
Qing dynasty
Yet controlling the "Mandate of Heaven" was a daunting task. The vastness of China's territory meant that there were only enough banner troops to garrison key
cities forming the backbone of a defense network that relied heavily on surrendered Ming soldiers. In addition, three surrendered Ming generals were singled out
for their contributions to the establishment of the Qing dynasty, ennobled as feudal princes (藩王), and given governorships over vast territories in Southern
China. The chief of these was Wu Sangui, who was given the provinces of Yunnan and Guizhou, while generals Shang Kexi and Geng Jingzhong were given Guangdong
and Fujian provinces respectively.
</item 10>

<item 11>
Sino-Tibetan relations during the Ming dynasty
In 1368, a Han Chinese revolt known as the Red Turban Rebellion toppled the Mongol Yuan dynasty in China. Zhu Yuanzhang then established the Ming dynasty,
ruling as the Hongwu Emperor (r. 1368–1398). It is not clear how much the early Ming court understood the civil war going on in Tibet between rival religious
sects, but the first emperor was anxious to avoid the same trouble that Tibet had caused for the Tang dynasty. Instead of recognizing the Phagmodru ruler, the
Hongwu Emperor sided with the Karmapa of the nearer Kham region and southeastern Tibet, sending envoys out in the winter of 1372–1373 to ask the Yuan
officeholders to renew their titles for the new Ming court.
</item 11>

<item 12>
Sino-Tibetan relations during the Ming dynasty
During the reign of the Jiajing Emperor (r. 1521–1567), the native Chinese ideology of Daoism was fully sponsored at the Ming court, while Tibetan Vajrayana and
even Chinese Buddhism were ignored or suppressed. Even the History of Ming states that the Tibetan lamas discontinued their trips to Ming China and its court at
this point. Grand Secretary Yang Tinghe under Jiajing was determined to break the eunuch influence at court which typified the Zhengde era, an example being the
costly escort of the eunuch Liu Yun as described above in his failed mission to Tibet. The court eunuchs were in favor of expanding and building new commercial
ties with foreign countries such as Portugal, which Zhengde deemed permissible since he had an affinity for foreign and exotic people.
</item 12>

<item 13>
Nanjing
Over two centuries after the removal of the capital to Beijing, Nanjing was destined to become the capital of a Ming emperor one more time. After the fall of
Beijing to Li Zicheng's rebel forces and then to the Manchu-led Qing dynasty in the spring of 1644, the Ming prince Zhu Yousong was enthroned in Nanjing in June
1644 as the Hongguang Emperor. His short reign was described by later historians as the first reign of the so-called Southern Ming dynasty.
</item 13>

<item 14>
1989 Tiananmen Square protests
Party and government leaders Name Position (s) in 1989 Deng Xiaoping Chairman of the Central Military Commission; de facto ``paramount leader ''Chen Yun
Chairman of the CPC Central Advisory Commission Zhao Ziyang General Secretary of the Communist Party of China First Vice-Chairman of the Central Military
Commission Li Peng Premier of the People's Republic of China Qiao Shi Secretary of the CPC Central Commission for Discipline Inspection Secretary of the CPC
Political and Legislative Affairs Committee Hu Qili First Secretary of the Secretariat of the Communist Party Yao Yilin First Vice Premier of the People's
Republic of China Yang Shangkun President of the People's Republic of China Vice-Chairman of the Central Military Commission Li Xiannian Chairman of the
Conference National Committee Wan Li Chairman of the Congress Standing Committee Wang Zhen Vice President of the People's Republic of China Jiang Zemin
Communist Party Shanghai Municipal Secretary Li Ximing Communist Party Beijing Municipal Secretary Zhu Rongji Mayor of Shanghai Chen Xitong Mayor of Beijing Hu
Jintao Communist Party Tibet Regional Secretary Wen Jiabao Chief of the General Office of the Communist Party of China Bold text indicates membership in the
Politburo Standing Committee Italics text indicates Great Eminent Officials
</item 14>

<item 15>
Nanjing
Nanjing has some of the oldest and finest museums in China. Nanjing Museum, formerly known as National Central Museum during ROC period, is the first modern
museum and remains as one of the leading museums in China having 400,000 items in its permanent collection,. The museum is notable for enormous collections of
Ming and Qing imperial porcelain, which is among the largest in the world. Other museums include the City Museum of Nanjing in the Chaotian Palace, the Oriental
Metropolitan Museum, the China Modern History Museum in the Presidential Palace, the Nanjing Massacre Memorial Hall, the Taiping Kingdom History Museum,
Jiangning Imperial Silk Manufacturing Museum, Nanjing Yunjin Museum, Nanjing City Wall Cultural Museum, Nanjing Customs Museum in Ganxi House, Nanjing
Astronomical History Museum, Nanjing Paleontological Museum, Nanjing Geological Museum, Nanjing Riverstones Museum, and other museums and memorials such Zheng
He Memorial, Jinling Four Modern Calligraphers Memorial.
</item 15>

<item 16>
Sino-Tibetan relations during the Ming dynasty
Throughout the following month, the Yongle Emperor and his court showered the Karmapa with presents. At Linggu Temple in Nanjing, he presided over the religious
ceremonies for the Yongle Emperor's deceased parents, while twenty-two days of his stay were marked by religious miracles that were recorded in five languages
on a gigantic scroll that bore the Emperor's seal. During his stay in Nanjing, Deshin Shekpa was bestowed the title "Great Treasure Prince of Dharma" by the
Yongle Emperor. Elliot Sperling asserts that the Yongle Emperor, in bestowing Deshin Shekpa with the title of "King" and praising his mystical abilities and
miracles, was trying to build an alliance with the Karmapa as the Mongols had with the Sakya lamas, but Deshin Shekpa rejected the Yongle Emperor's offer. In
fact, this was the same title that Kublai Khan had offered the Sakya Phagpa lama, but Deshin Shekpa persuaded the Yongle Emperor to grant the title to religious
leaders of other Tibetan Buddhist sects.
</item 16>

<item 17>
Sino-Tibetan relations during the Ming dynasty
In his usurpation of the throne from the Jianwen Emperor (r. 1398–1402), the Yongle Emperor was aided by the Buddhist monk Yao Guangxiao, and like his father,
the Hongwu Emperor, the Yongle Emperor was "well-disposed towards Buddhism", claims Rossabi. On March 10, 1403, the Yongle Emperor invited Deshin Shekpa, 5th
Karmapa Lama (1384–1415), to his court, even though the fourth Karmapa had rejected the invitation of the Hongwu Emperor. A Tibetan translation in the 16th
century preserves the letter of the Yongle Emperor, which the Association for Asian Studies notes is polite and complimentary towards the Karmapa. The letter of
invitation reads,
</item 17>

<item 18>
Princess Pingyi
It is not known when she was born to Yuan Dan (元亶) the Prince of Qinghe, a grandson of Emperor Xiaowen, but what is known is that during the reign of Emperor
Xiaowu (532-535), she was created the Princess Pingyi. In 534, Emperor Xiaowu, seeking to escape the grasp of Gao Huan, fled west from the capital Luoyang to
the domain of the independent general Yuwen Tai. Gao Huan subsequently made her brother Yuan Shanjian emperor (as Emperor Xiaojing), signifying a division of
Northern Wei into Eastern Wei (with Emperor Xiaojing as emperor) and Western Wei (with Emperor Xiaowu as emperor). She was subsequently given to Gao Huan's son
Gao Cheng as his wife, although the date of the marriage is not known.
</item 18>

<item 19>
Nanjing
A monument to the huge human cost of some of the gigantic construction projects of the early Ming dynasty is the Yangshan Quarry (located some 15–20 km (9–12
mi) east of the walled city and Ming Xiaoling mausoleum), where a gigantic stele, cut on the orders of the Yongle Emperor, lies abandoned, just as it was left
600 years ago when it was understood it was impossible to move or complete it.
</item 19>

<item 20>
Qing dynasty
In the wake of these external defeats, the Guangxu Emperor initiated the Hundred Days' Reform of 1898. Newer, more radical advisers such as Kang Youwei were
given positions of influence. The emperor issued a series of edicts and plans were made to reorganize the bureaucracy, restructure the school system, and
appoint new officials. Opposition from the bureaucracy was immediate and intense. Although she had been involved in the initial reforms, the empress dowager
stepped in to call them off, arrested and executed several reformers, and took over day-to-day control of policy. Yet many of the plans stayed in place, and the
goals of reform were implanted.
</item 20>

<item 21>
Nanjing
Both the Qing viceroy and the Taiping king resided in buildings that would later be known as the Presidential Palace. When Qing forces led by Zeng Guofan retook
the city in 1864, a massive slaughter occurred in the city with over 100,000 estimated to have committed suicide or fought to the death. Since the Taiping
Rebellion began, Qing forces allowed no rebels speaking its dialect to surrender. This policy of mass murder of civilians occurred in Nanjing.
</item 21>

<item 22>
Nanjing
As a major Chinese city, Nanjing is home to many professional sports teams. Jiangsu Sainty, the football club currently staying in Chinese Super League, is a
long-term tenant of Nanjing Olympic Sports Center. Jiangsu Nangang Basketball Club is a competitive team which has long been one of the major clubs fighting for
the title in China top level league, CBA. Jiangsu Volleyball men and women teams are also traditionally considered as at top level in China volleyball league.
</item 22>

<item 23>
Sino-Tibetan relations during the Ming dynasty
Despite this glowing message by the Emperor, Chan writes that a year later in 1446, the Ming court cut off all relations with the Karmapa hierarchs. Until then,
the court was unaware that Deshin Shekpa had died in 1415. The Ming court had believed that the representatives of the Karma Kagyu who continued to visit the
Ming capital were sent by the Karmapa.
</item 23>

<item 24>
Sino-Tibetan relations during the Ming dynasty
Even though the Gelug exchanged gifts with and sent missions to the Ming court up until the 1430s, the Gelug was not mentioned in the Mingshi or the Mingshi Lu.
On this, historian Li Tieh-tseng says of Tsongkhapa's refusal of Ming invitations to visit the Yongle Emperor's court:
</item 24>

<item 25>
Qing dynasty
The formal structure of the Qing government centered on the Emperor as the absolute ruler, who presided over six Boards (Ministries[c]), each headed by two
presidents[d] and assisted by four vice presidents.[e] In contrast to the Ming system, however, Qing ethnic policy dictated that appointments were split between
Manchu noblemen and Han officials who had passed the highest levels of the state examinations. The Grand Secretariat,[f] which had been an important
policy-making body under the Ming, lost its importance during the Qing and evolved into an imperial chancery. The institutions which had been inherited from the
Ming formed the core of the Qing "Outer Court," which handled routine matters and was located in the southern part of the Forbidden City.
</item 25>

<item 26>
Nanjing
The first emperor of the Ming dynasty, Zhu Yuanzhang (the Hongwu Emperor), who overthrew the Yuan dynasty, renamed the city Yingtian, rebuilt it, and made it
the dynastic capital in 1368. He constructed a 48 km (30 mi) long city wall around Yingtian, as well as a new Ming Palace complex, and government halls. It took
200,000 laborers 21 years to finish the project. The present-day City Wall of Nanjing was mainly built during that time and today it remains in good condition
and has been well preserved. It is among the longest surviving city walls in China. The Jianwen Emperor ruled from 1398 to 1402.
</item 26>

<item 27>
Sino-Tibetan relations during the Ming dynasty
The Xuande Emperor (r. 1425–1435) even granted this disciple Chosrje Shākya Yeshes the title of a "King" (王). This title does not appear to have held any
practical meaning, or to have given its holder any power, at Tsongkhapa's Ganden Monastery. Wylie notes that this—like the Karma Kargyu—cannot be seen as a
reappointment of Mongol Yuan offices, since the Gelug school was created after the fall of the Yuan dynasty.
</item 27>

<item 28>
Sino-Tibetan relations during the Ming dynasty
As evident in his imperial edicts, the Hongwu Emperor was well aware of the Buddhist link between Tibet and China and wanted to foster it. Rolpe Dorje, 4th
Karmapa Lama (1340–1383) rejected the Hongwu Emperor's invitation, although he did send some disciples as envoys to the court in Nanjing. The Hongwu Emperor
also entrusted his guru Zongluo, one of many Buddhist monks at court, to head a religious mission into Tibet in 1378–1382 in order to obtain Buddhist texts.
</item 28>

<item 29>
Hundred Days' Reform
The Hundred Days' Reform was a failed 104 - day national, cultural, political, and educational reform movement from 11 June to 22 September 1898 in late Qing
dynasty China. It was undertaken by the young Guangxu Emperor and his reform - minded supporters. Following the issuing of the reformative edicts, a coup d'état
(``The Coup of 1898 '', Wuxu Coup) was perpetrated by powerful conservative opponents led by Empress Dowager Cixi.
</item 29>

<item 30>
Nanjing
As the center of the empire, early-Ming Nanjing had worldwide connections. It was home of the admiral Zheng He, who went to sail the Pacific and Indian Oceans,
and it was visited by foreign dignitaries, such as a king from Borneo (Boni 渤泥), who died during his visit to China in 1408. The Tomb of the King of Boni, with
a spirit way and a tortoise stele, was discovered in Yuhuatai District (south of the walled city) in 1958, and has been restored.
</item 30>

<item 31>
Sino-Tibetan relations during the Ming dynasty
Shih-Shan Henry Tsai writes that the Yongle Emperor sent his eunuch Yang Sanbao into Tibet in 1413 to gain the allegiance of various Tibetan princes, while the
Yongle Emperor paid a small fortune in return gifts for tributes in order to maintain the loyalty of neighboring vassal states such as Nepal and Tibet. However,
Van Praag states that Tibetan rulers upheld their own separate relations with the kingdoms of Nepal and Kashmir, and at times "engaged in armed confrontation
with them."
</item 31>

<item 32>
History of the Ming dynasty
After lying dormant and dilapidated for decades, the Grand Canal was restored under the Yongle Emperor's rule from 1411 -- 1415. The impetus for restoring the
canal was to solve the perennial problem of shipping grain north to Beijing. Shipping the annual 4,000,000 shi (one shi is equal to 107 liters) was made
difficult with an inefficient system of shipping grain through the East China Sea or by several different inland canals that necessitated the transferring of
grain onto several different barge types in the process, including shallow and deep - water barges. William Atwell quotes Ming dynasty sources that state the
amount of collected tax grain was actually 30 million shi (93 million bushels), much larger than what Brook notes. The Yongle Emperor commissioned some 165,000
workers to dredge the canal bed in western Shandong and built a series of fifteen canal locks. The reopening of the Grand Canal had implications for Nanjing as
well, as it was surpassed by the well - positioned city of Suzhou as the paramount commercial center of China.
</item 32>

<item 33>
Sino-Tibetan relations during the Ming dynasty
During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that
the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin
Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma
Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement
made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions
from him.
</item 33>

<item 34>
Zheng He
Zheng He (Chinese: 鄭和; 1371 -- 1433 or 1435) was a Chinese mariner, explorer, diplomat, fleet admiral, and enslaved court eunuch during China's early Ming
dynasty. He was originally born as Ma He in a Muslim family, later adopted the conferred surname Zheng from Emperor Yongle. Zheng commanded expeditionary
voyages to Southeast Asia, South Asia, Western Asia, and East Africa from 1405 to 1433. His larger ships stretched 120 meters or more in length. These carried
hundreds of sailors on four tiers of decks.
</item 34>

<item 35>
Yao Ming
Yao was pressured to enter the NBA draft in 1999 by Li Yaomin, the deputy general manager of the Shanghai Sharks. Li also influenced Yao to sign a contract for
Evergreen Sports Inc. to serve as his agent. The agreement entitled Evergreen to 33% of Yao's earnings, but the contract was later determined to be invalid.When
Yao decided to enter the 2002 NBA draft, a group of advisers was formed that came to be known as "Team Yao". The team consisted of Yao's negotiator, Erik Zhang;
his NBA agent, Bill Duffy; his Chinese agent, Lu Hao; University of Chicago economics professor John Huizinga; and the vice president for marketing at BDA
Sports Management, Bill Sanders. Yao was widely predicted to be picked number one overall. However, some teams were concerned about Yao's NBA eligibility
because of uncertainty over whether the CBA would let Yao play in the United States.Shortly after Wang Zhizhi refused to return to China to play for the
national team and was subsequently banned from playing for China, the CBA stipulated that Yao would have to return to play for the national team.
</item 35>

<item 36>
Zhejiang
The Song dynasty reëstablished unity around 960. Under the Song, the prosperity of South China began to overtake that of North China. After the north was lost
to the Jurchen Jin dynasty in 1127 following the Jingkang Incident, Hangzhou became the capital of the Southern Song under the name Lin'an. Renowned for its
prosperity and beauty, it may have been the largest city in the world at the time. From then on, north Zhejiang and neighboring south Jiangsu have been
synonymous with luxury and opulence in Chinese culture. The Mongol conquest and the establishment of the Yuan dynasty in 1279 ended Hangzhou's political clout,
but its economy continued to prosper. Marco Polo visited the city, which he called "Kinsay" (after the Chinese Jingshi, meaning "Capital City") claiming it was
"the finest and noblest city in the world".
</item 36>

<item 37>
Sino-Tibetan relations during the Ming dynasty
A. Tom Grunfeld says that Tsongkhapa claimed ill health in his refusal to appear at the Ming court, while Rossabi adds that Tsongkhapa cited the "length and
arduousness of the journey" to China as another reason not to make an appearance. This first request by the Ming was made in 1407, but the Ming court sent
another embassy in 1413, this one led by the eunuch Hou Xian (候顯; fl. 1403–1427), which was again refused by Tsongkhapa. Rossabi writes that Tsongkhapa did not
want to entirely alienate the Ming court, so he sent his disciple Chosrje Shākya Yeshes to Nanjing in 1414 on his behalf, and upon his arrival in 1415 the
Yongle Emperor bestowed upon him the title of "State Teacher"—the same title earlier awarded the Phagmodrupa ruler of Tibet. The Xuande Emperor (r.
</item 37>

<item 38>
Sino-Tibetan relations during the Ming dynasty
The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor (r. 1435–1449) addressed to the Karmapa in 1445, written
after the latter's agent had brought holy relics to the Ming court. Zhengtong had the following message delivered to the Great Treasure Prince of Dharma, the
Karmapa:
</item 38>

<item 39>
Sino-Tibetan relations during the Ming dynasty
Chen Qingying, Professor of History and Director of the History Studies Institute under the China Tibetology Research Center in Beijing, writes that the Ming
court conferred new official positions on ex-Yuan Tibetan leaders of the Phachu Kargyu and granted them lower-ranking positions. Of the county (zong or dzong)
leaders of Neiwo Zong and Renbam Zong, Chen states that when "the Emperor learned the actual situation of the Phachu Kargyu, the Ming court then appointed the
main Zong leaders to be senior officers of the Senior Command of Dbus and Gtsang." The official posts that the Ming court established in Tibet, such as senior
and junior commanders, offices of Qianhu (in charge of 1,000 households), and offices of Wanhu (in charge of 10,000 households), were all hereditary positions
according to Chen, but he asserts that "the succession of some important posts still had to be approved by the emperor," while old imperial mandates had to be
returned to the Ming court for renewal.
</item 39>

<item 40>
Emperor Yuan of Liang
Emperor Yuan of Liang () (16 September 508 – 27 January 555), personal name Xiao Yi (蕭繹), courtesy name Shicheng (世誠), nickname Qifu (七符), was an emperor of the
Chinese Liang Dynasty. After his father Emperor Wu and brother Emperor Jianwen were successively taken hostage and controlled by the rebel general Hou Jing,
Xiao Yi was largely viewed as the "de facto" leader of Liang, and after defeating Hou in 552 declared himself emperor. In 554, after offending Yuwen Tai, the
paramount general of rival Western Wei, Western Wei forces descended on and captured his capital Jiangling (江陵, in modern Jingzhou, Hubei), executing him and
instead declaring his nephew Xiao Cha (Emperor Xuan) the Emperor of Liang.
</item 40>

<item 41>
Nanjing
There are two major sports centers in Nanjing, Wutaishan Sports Center and Nanjing Olympic Sports Center. Both of these two are comprehensive sports centers,
including stadium, gymnasium, natatorium, tennis court, etc. Wutaishan Sports Center was established in 1952 and it was one of the oldest and most advanced
stadiums in early time of People's Republic of China.
</item 41>

<item 42>
Nanjing
Nanjing ( listen; Chinese: 南京, "Southern Capital") is the city situated in the heartland of lower Yangtze River region in China, which has long been a major
centre of culture, education, research, politics, economy, transport networks and tourism. It is the capital city of Jiangsu province of People's Republic of
China and the second largest city in East China, with a total population of 8,216,100, and legally the capital of Republic of China which lost the mainland
during the civil war. The city whose name means "Southern Capital" has a prominent place in Chinese history and culture, having served as the capitals of
various Chinese dynasties, kingdoms and republican governments dating from the 3rd century AD to 1949. Prior to the advent of pinyin romanization, Nanjing's
city name was spelled as Nanking or Nankin.
</item 42>

<item 43>
Sino-Tibetan relations during the Ming dynasty
Some scholars note that Tibetan leaders during the Ming frequently engaged in civil war and conducted their own foreign diplomacy with neighboring states such
as Nepal. Some scholars underscore the commercial aspect of the Ming-Tibetan relationship, noting the Ming dynasty's shortage of horses for warfare and thus the
importance of the horse trade with Tibet. Others argue that the significant religious nature of the relationship of the Ming court with Tibetan lamas is
underrepresented in modern scholarship. In hopes of reviving the unique relationship of the earlier Mongol leader Kublai Khan (r. 1260–1294) and his spiritual
superior Drogön Chögyal Phagpa (1235–1280) of the Sakya school of Tibetan Buddhism, the Yongle Emperor (r. 1402–1424) made a concerted effort to build a secular
and religious alliance with Deshin Shekpa (1384–1415), the Karmapa of the Karma Kagyu school. However, the Yongle Emperor's attempts were unsuccessful.
</item 43>

<item 44>
Heian period
Following Kammu's death in 806 and a succession struggle among his sons, two new offices were established in an effort to adjust the Taika-Taihō administrative
structure. Through the new Emperor's Private Office, the emperor could issue administrative edicts more directly and with more self-assurance than before. The
new Metropolitan Police Board replaced the largely ceremonial imperial guard units. While these two offices strengthened the emperor's position temporarily,
soon they and other Chinese-style structures were bypassed in the developing state. In 838 the end of the imperial-sanctioned missions to Tang China, which had
begun in 630, marked the effective end of Chinese influence. Tang China was in a state of decline, and Chinese Buddhists were severely persecuted, undermining
Japanese respect for Chinese institutions. Japan began to turn inward.
</item 44>

<item 45>
Nanjing
Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying
culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is
in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu,
founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on
the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of
present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.
</item 45>

<item 46>
Nanjing
Nanjing has been the educational centre in southern China for more than 1700 years. There are 75 institutions of higher learning till 2013. The number of
National key laboratories, National key disciplines and the academicians of Chinese Academy of Sciences and Chinese Academy of Engineering all rank third in the
nation. It boasts some of the most prominent educational institutions in the region, some of which are listed as follows:
</item 46>

<item 47>
Sino-Tibetan relations during the Ming dynasty
In order to seek out the Karmapa, the Yongle Emperor dispatched his eunuch Hou Xian and the Buddhist monk Zhi Guang (d. 1435) to Tibet. Traveling to Lhasa
either through Qinghai or via the Silk Road to Khotan, Hou Xian and Zhi Guang did not return to Nanjing until 1407.
</item 47>

<item 48>
Sino-Tibetan relations during the Ming dynasty
According to Tibetologist John Powers, Tibetan sources counter this narrative of titles granted by the Chinese to Tibetans with various titles which the
Tibetans gave to the Chinese emperors and their officials. Tribute missions from Tibetan monasteries to the Chinese court brought back not only titles, but
large, commercially valuable gifts which could subsequently be sold. The Ming emperors sent invitations to ruling lamas, but the lamas sent subordinates rather
than coming themselves, and no Tibetan ruler ever explicitly accepted the role of being a vassal of the Ming.
</item 48>

<item 49>
Sino-Tibetan relations during the Ming dynasty
The Ming dynasty granted titles to lamas of schools such as the Karmapa Kargyu, but the latter had previously declined Mongol invitations to receive titles.
When the Ming Yongle Emperor invited Je Tsongkhapa (1357–1419), founder of the Gelug school, to come to the Ming court and pay tribute, the latter declined.
Wang and Nyima write that this was due to old age and physical weakness, and also because of efforts being made to build three major monasteries. Chen Qingying
states that Tsongkhapa wrote a letter to decline the Emperor's invitation, and in this reply, Tsongkhapa wrote:
</item 49>

<item 50>
Nanjing
Zhu Yousong, however, fared a lot worse than his ancestor Zhu Yuanzhang three centuries earlier. Beset by factional conflicts, his regime could not offer
effective resistance to Qing forces, when the Qing army, led by the Manchu prince Dodo approached Jiangnan the next spring. Days after Yangzhou fell to the
Manchus in late May 1645, the Hongguang Emperor fled Nanjing, and the imperial Ming Palace was looted by local residents. On June 6, Dodo's troops approached
Nanjing, and the commander of the city's garrison, Zhao the Earl of Xincheng, promptly surrendered the city to them. The Manchus soon ordered all male residents
of the city to shave their heads in the Manchu queue way. They requisitioned a large section of the city for the bannermen's cantonment, and destroyed the
former imperial Ming Palace, but otherwise the city was spared the mass murders and destruction that befell Yangzhou.
</item 50>
=== END ITEM id=1f703769c9caa263 ===

=== ITEM id=7daf400ebadf2f9a ===
Gold sentences and facts:
Sentence 0: Vila Franca de Xira () is a municipality in the Lisbon District in Portugal. The population in 2011 was 136,886, in an area of 318.19 km². Situated on both banks of the Tagus River, 32 km north-east of the Portuguese capital Lisbon, settlement in the area dates back to neolithic times, as evidenced by findings in the Cave of Pedra Furada. Vila Franca de Xira is said to have been founded by French followers of Portugal's first king, Afonso Henriques, around 1200.
  Fact 0.0: Vila Franca de Xira is a municipality in the Lisbon District in Portugal.
  Fact 0.1: The population of Vila Franca de Xira in 2011 was 136,886.
  Fact 0.2: Vila Franca de Xira has an area of 318.19 km².
  Fact 0.3: Vila Franca de Xira is situated on both banks of the Tagus River.
  Fact 0.4: Vila Franca de Xira is 32 km north-east of the Portuguese capital Lisbon.
  Fact 0.5: Settlement in the Vila Franca de Xira area dates back to neolithic times.
  Fact 0.6: Evidence of neolithic settlement includes findings in the Cave of Pedra Furada.
  Fact 0.7: Vila Franca de Xira is said to have been founded by French followers of Portugal's first king, Afonso Henriques.
  Fact 0.8: Vila Franca de Xira is said to have been founded around 1200.
Sentence 1: Póvoa de Santa Iria e Forte da Casa is a civil parish in the municipality of Vila Franca de Xira, Portugal. It was formed in 2013 by the merger of the former parishes Póvoa de Santa Iria and Forte da Casa. The population in 2011 was 40,404, in an area of 9.16 km².
  Fact 1.0: Póvoa de Santa Iria e Forte da Casa is a civil parish in the municipality of Vila Franca de Xira, Portugal.
  Fact 1.1: Póvoa de Santa Iria e Forte da Casa was formed in 2013 by the merger of the former parishes Póvoa de Santa Iria and Forte da Casa.
  Fact 1.2: The population of Póvoa de Santa Iria e Forte da Casa in 2011 was 40,404.
  Fact 1.3: Póvoa de Santa Iria e Forte da Casa has an area of 9.16 km².

Retrieved items:
<item 1>
Santiago de Cassurrães e Póvoa de Cervães
Santiago de Cassurrães e Póvoa de Cervães is a civil parish in the municipality of Mangualde, Portugal. It was formed in 2013 by the merger of the former
parishes Santiago de Cassurrães and Póvoa de Cervães. The population in 2011 was 1,414, in an area of 30.03 km².
</item 1>

<item 2>
Greater Metropolitan Area of Minho
Greater Metropolitan Area of Minho () is a former administrative division in Portugal. Founded in 2004, it consisted of 12 municipalities in the north of the
country: Amares, Barcelos, Braga, Cabeceiras de Basto, Fafe, Guimarães, Póvoa de Lanhoso, Terras de Bouro, Vieira do Minho, Vila Nova de Famalicão, Vila Verde
and Vizela, all of them part of the former Braga District. It was disbanded in 2009, when the intermunicipal communities Ave and Cávado were formed.
</item 2>

<item 3>
Sobrado, A Pobra de Trives
Sobrado (San Salvador) is a parish in A Pobra de Trives municipality, Ourense province, Galicia region of north-west Spain. It lies towards the north-east of
the province.
</item 3>

<item 4>
Vila Franca de Xira
Vila Franca de Xira () is a municipality in the Lisbon District in Portugal. The population in 2011 was 136,886, in an area of 318.19 km². Situated on both
banks of the Tagus River, 32 km north-east of the Portuguese capital Lisbon, settlement in the area dates back to neolithic times, as evidenced by findings in
the Cave of Pedra Furada. Vila Franca de Xira is said to have been founded by French followers of Portugal's first king, Afonso Henriques, around 1200.
</item 4>

<item 5>
Pola de Siero
Pola de Siero (in Asturian and as official name La Pola Siero, and also known as La Pola colloquially) is a town in the autonomous community of Asturias on the
north coast of the Kingdom of Spain. It is the administrative capital of the municipality (concejo) of Siero. Pola de Siero is located in the centre of
Asturias, approximately 16 km east of the regional Capital Oviedo and 16 km south of Gijón.
</item 5>

<item 6>
Ipiguá
Ipiguá is a municipality in the state of São Paulo, Brazil. The population is 5,022 (2015 est.) in an area of 136 km². Ipiguá is located 20 km from São José do
Rio Preto. The municipality belongs to the Microregion of São José do Rio Preto.
</item 6>

<item 7>
Póvoa de Santa Iria e Forte da Casa
Póvoa de Santa Iria e Forte da Casa is a civil parish in the municipality of Vila Franca de Xira, Portugal. It was formed in 2013 by the merger of the former
parishes Póvoa de Santa Iria and Forte da Casa. The population in 2011 was 40,404, in an area of 9.16 km².
</item 7>

<item 8>
Santo Antônio da Alegria
Santo Antônio da Alegria is a municipality in the northern part of the state of São Paulo in Brazil. The population is 6,739 (2015 est.) in an area of 310.29
km². The elevation is 791 m. A neighboring municipality is São Sebastião do Paraíso in Minas Gerais to the northeast.
</item 8>

<item 9>
São Pedro de Alva e São Paio do Mondego
São Pedro de Alva e São Paio do Mondego is a civil parish in the municipality of Penacova, Portugal. It was formed in 2013 by the merger of the former parishes
São Pedro de Alva and São Paio do Mondego. The population in 2011 was 1,818, in an area of 37.94 km².
</item 9>

<item 10>
Barizo
Barizo is a fishing town in the northern part of Spain, specifically along the Costa da Morte in the province of A Coruña in the autonomous region of Galicia.
</item 10>
=== END ITEM id=7daf400ebadf2f9a ===
