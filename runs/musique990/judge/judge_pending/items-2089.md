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

This file has 2 items.

=== ITEM id=f9cf3dcacfec3d1c ===
Gold sentences and facts:
Sentence 0: The character was played by Claudia Wells in Back to the Future. However, Wells was not available to film the sequels for personal reasons, and the role was recast to Elisabeth Shue although Wells reprised her role as Jennifer in Back to the Future: The Game as a punk rock version of her character. Consequently, the opening scene of Back to the Future Part II was re-shot with Shue taking Wells' place, rather than using the ending of Back to the Future. In the spin - off Back to the Future: the Animated Series, Jennifer was voiced by Cathy Cavadini.
  Fact 0.0: The character was played by Claudia Wells in Back to the Future.
  Fact 0.1: Claudia Wells was not available to film the sequels of Back to the Future for personal reasons.
  Fact 0.2: The role of the character was recast to Elisabeth Shue.
  Fact 0.3: Claudia Wells reprised her role as Jennifer in Back to the Future: The Game.
  Fact 0.4: In Back to the Future: The Game, Claudia Wells played Jennifer as a punk rock version of her character.
  Fact 0.5: The opening scene of Back to the Future Part II was re-shot with Elisabeth Shue taking the place of Claudia Wells.
  Fact 0.6: The opening scene of Back to the Future Part II was re-shot rather than using the ending of Back to the Future.
  Fact 0.7: The re-shoot of the opening scene was a consequence of the recasting.
  Fact 0.8: In the spin-off Back to the Future: The Animated Series, Jennifer was voiced by Cathy Cavadini.
Sentence 1: Marty Jr. and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
  Fact 1.0: Marty Jr. is portrayed by Michael J. Fox.
  Fact 1.1: Marlene McFly is portrayed by Michael J. Fox.
  Fact 1.2: Marty Jr. and Marlene McFly are the future fraternal twin son and daughter of Marty McFly and Jennifer Parker in Part II.

Retrieved items:
<item 1>
Seed of Chucky
Brad Dourif as the voice of Chucky Jennifer Tilly as herself / the voice of Tiffany Billy Boyd as the voice of Glen Beans El - Balawi as Human Glen Kristina
Hewitt as Human Glenda Redman as himself Hannah Spearritt as Joan John Waters as Pete Peters Jason Flemyng as himself / Santa Steve Lawton as Stan Tony Gardner
as himself Rebecca Santos as Fulvia Keith - Lee Castle as Bill ``Psychs ''Sykes Paul Grossman as Little Boy Simon James Morgan as Richard Stephanie Chambers as
Claudia's mom Betty Simons - Denville as Claudia
</item 1>

<item 2>
The Cleveland Show
Reagan Gomez - Preston plays Roberta Tubbs, the stepdaughter of Cleveland. Gomez has stated that she uses her own voice to portray Roberta, and that she herself
gets mistaken for a fifteen - year - old over the phone ``all the time. ''Before Gomez was cast as Roberta, Nia Long (who co-starred with Lathan in The Best Man
franchise) provided the character's voice during the first thirteen episodes. According to Long, she was replaced because producers decided they wanted an
actress with a younger - sounding voice, given that the character is a teenager.
</item 2>

<item 3>
Back to the Future Part III
"Back to the Future Part III" was filmed in California and Arizona, and was produced on a $40 million budget back-to-back with "Part II". "Part III" was
released in the United States on May 25, 1990, six months after the previous installment. "Part III" earned $244.5 million worldwide, making it the
sixth-highest-grossing film of 1990.
</item 3>

<item 4>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 4>

<item 5>
Pamela Adlon
Pamela Fionna Adlon (née Segall; born July 9, 1966) is an American actress, voice actress, screenwriter, producer, and director. Adlon voiced Bobby Hill on King
of the Hill, for which she won an Emmy Award, and the title character from the Pajama Sam video games. She is also known for playing Dolores in Grease 2 and
Ashley Spinelli on the animated series Recess, and for her appearances on Californication and Louie, on which she is also a consulting producer. Adlon currently
stars in and writes the FX comedy television series Better Things, which has won a Peabody Award, which she co-created with Louis C.K.
</item 5>

<item 6>
Linda Cardellini
Linda Edna Cardellini (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and Geeks, Samantha Taggart on ER, Velma
Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series Mad Men, Meg Rayburn on the Netflix
original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for voicing roles in animated projects
such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity Falls, and Megan in Sanjay and
Craig.
</item 6>

<item 7>
Freaky Friday (2003 film)
Anna Coleman is an average teenager with a stressful life due to her stodgy widowed mother, Tess, and annoying younger brother, Harry. The conflicts revolve
around: Tess's upcoming second marriage to Ryan, which Anna is not emotionally ready for due to her father's death three years before; Anna's pop rock band -
Pink Slip - which Tess hates because according to Anna, she thinks that they are all noise; Anna's claims about her archrival, Stacey Hinkhouse, who does n't
stop tormenting her and has Tess convinced that she and Anna are still best friends like they used to be; and her sadistic English teacher, Mr. Elton Bates, who
gives her an ``F ''on everything she does no matter how hard she tries. Tess also disapproves of Anna's crush, Jake, an older student. To make matters worse,
Anna gets detention twice during the school day. One for backtalking to Mr. Bates in the hallway, and another for hitting Stacey in the back with a volleyball
on purpose during physical education after Stacey did it multiple times to her on purpose and got away scot free.
</item 7>

<item 8>
Journey 2: The Mysterious Island
Vanessa Hudgens as Kailani Laguatan Gabato's daughter whom Sean falls in love with and who is part of the father - daughter tour guide team.
</item 8>

<item 9>
The Parent Trap (1961 film)
The Parent Trap is a 1961 Walt Disney Technicolor film. It stars Hayley Mills (in a dual role), Maureen O'Hara and Brian Keith in a story about teenage twins on
a quest to reunite their divorced parents. The screenplay by the film's director David Swift was based upon the 1949 book Lottie and Lisa (German: Das Doppelte
Lottchen) by Erich Kästner. The Parent Trap was nominated for two Academy Awards, was broadcast on television, saw three television sequels, was remade in 1998
with Lindsay Lohan, and has been released on digital stereo LaserDisc format in 1986 as well as VHS and DVD in 2000. The original film was Mills' second of six
films for Disney.
</item 9>

<item 10>
Back to the Future Part II
Back to the Future Part II is a 1989 American science fiction film directed by Robert Zemeckis and written by Bob Gale. It is the sequel to the 1985 film Back
to the Future and the second installment in the Back to the Future trilogy. The film stars Michael J. Fox, Christopher Lloyd, Thomas F. Wilson, and Lea
Thompson. In the plot, Marty McFly (Fox) and his friend Dr. Emmett ``Doc ''Brown (Lloyd) travel to 2015, where bully Biff Tannen (Wilson) steals Doc's DeLorean
time machine and uses it to alter history for the worse.
</item 10>

<item 11>
Million Dollar Baby
Margo Martindale as Earline Fitzgerald, Maggie's selfish mother. Riki Lindhome as Mardell Fitzgerald, Maggie's welfare - cheating sister. Michael Peña as Omar,
a boxer and Shawrelle's best friend. Benito Martinez as Billie's manager Grant L. Roberts as Billie's cut man, (trainer) trained Hilary Swank off screen for her
Academy Award - winning role Bruce MacVittie as Mickey Mack, a rival of Dunn. David Powledge as Counterman at Diner Joe D'Angerio as Cut Man Aaron Stretch as
Himself Don Familton as Ring Announcer
</item 11>

<item 12>
Valley Girls
``Valley Girls ''provides insight on the mysterious past of character Lily van der Woodsen (played by Kelly Rutherford as an adult and Brittany Snow as a
teenager) through a series of flashbacks to her life as a teenager in the 1980s. In the past, Lily runs away from her wealthy parents to live in the San
Fernando Valley with her sister Carol Rhodes (Krysten Ritter), the black sheep of the family. In the present, Lily's daughter Serena van der Woodsen (Blake
Lively) rebels against her mother while her classmates prepare for the Prom. The episode introduces the main cast of Valley Girls as guest actors.
</item 12>

<item 13>
Ralph Breaks the Internet
Jane Lynch as Sergeant Tamora Jean Calhoun, the lead character of Hero's Duty and Fix - It Felix Jr.'s wife.
</item 13>

<item 14>
Danica McKellar
Danica Mae McKellar (born January 3, 1975) is an American actress, voice actress, mathematics writer, and education advocate. She played Kevin Arnold's on - off
girlfriend Winnie Cooper in the television series The Wonder Years.
</item 14>

<item 15>
Andy Barclay
Andy Barclay Child's Play character Andy in Child's Play 2 First appearance Child's Play Created by Don Mancini Portrayed by Alex Vincent (1 - 2, 6 - 7) Justin
Whalin (3) Information Full name Andrew William Barclay Gender Male Family Karen Barclay (mother) Mr. Barclay (deceased father) Michael Norris (stepfather) Kyle
(foster sister) Phil Simpson (deceased foster father) Joanne Simpson (deceased foster mother) Nationality American
</item 15>

<item 16>
Back to the Future
Back to the Future is a 1985 American science - fiction adventure comedy film directed by Robert Zemeckis and written by Zemeckis and Bob Gale. It stars Michael
J. Fox as teenager Marty McFly, who is sent back in time to 1955, where he meets his future parents in high school and accidentally becomes his mother's
romantic interest. Christopher Lloyd portrays the eccentric scientist Dr. Emmett ``Doc ''Brown, Marty's friend who helps him repair the damage to history by
helping Marty cause his parents to fall in love. Marty and Doc must also find a way to return Marty to 1985.
</item 16>

<item 17>
Elisabeth Shue
Elisabeth Judson Shue (born October 6, 1963) is an American actress, known for her roles in the films The Karate Kid (1984), Adventures in Babysitting (1987),
Cocktail (1988), Back to the Future Part II (1989), Back to the Future Part III (1990), Soapdish (1991), Leaving Las Vegas (1995), The Saint (1997), and Hollow
Man (2000). She has won several acting awards and has been nominated for an Academy Award, a Golden Globe and a BAFTA. She starred as Julie Finlay in the CBS
police drama CSI: Crime Scene Investigation from 2012 to 2015.
</item 17>

<item 18>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardener, in the Netflix
Original Series Atypical.
</item 18>

<item 19>
Linda Cardellini
Linda Edna Cardellini / kɑːrdɛlɪni / kar - DEL - i - NEE (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and
Geeks, Samantha Taggart on ER, Velma Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series
Mad Men, Meg Rayburn on the Netflix original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for
voicing roles in animated projects such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity
Falls, and Megan in Sanjay and Craig.
</item 19>

<item 20>
Back to the Future (franchise)
The "Back to the Future" franchise is an American science fiction–adventure comedy film series written and directed by Robert Zemeckis, produced by Bob Gale and
Neil Canton for Steven Spielberg's Amblin Entertainment, and distributed by Universal Pictures. The franchise follows the adventures of a high school student,
Marty McFly (Michael J. Fox), and an eccentric scientist, Dr. Emmett L. Brown (Christopher Lloyd), as they use a DeLorean time machine to time travel to
different periods in the history of Hill Valley, California.
</item 20>

<item 21>
Daddy's Home 2
Following the events of the first film, Brad and Dusty (Will Ferrell and Mark Wahlberg) must deal with their intrusive fathers, Don and Kurt (John Lithgow and
Mel Gibson) during the holidays, along with Dusty's conflict with his stepchild's biological father, Roger (John Cena).
</item 21>

<item 22>
Back to the Future Part II
On October 26, 1985, Dr. Emmett Brown arrives in his flying time machine and persuades Marty McFly and his girlfriend, Jennifer Parker, to come back to the
future with him to help their future children. Biff Tannen witnesses their departure. They arrive on October 21, 2015, where Doc electronically knocks out
Jennifer and leaves her asleep in an alley, explaining that she should not have too much knowledge of future events. He has Marty pose as his own son and
lookalike Marty Jr. to refuse an offer to participate in a robbery with Biff's grandson Griff, thus saving both of Marty's children from prison.
</item 22>

<item 23>
DeLorean time machine
The DeLorean time machine is a fictional automobile - based time travel device featured in the Back to the Future franchise. In the feature film series, Dr.
Emmett Brown builds a time machine based on a DeLorean DMC - 12 car, to gain insights into history and the future. Instead, he ends up using it to travel over
130 years of Hill Valley history (from 1885 to 2015) with Marty McFly to change the past for the better and to undo the negative effects of time travel. One of
the cars used in filming is on display at Universal Studios Hollywood and the official Back to the Future DeLorean can be viewed at the Petersen Automotive
Museum.
</item 23>

<item 24>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 24>

<item 25>
Claudia Wells
Claudia Grace Wells (born July 5, 1966) is an American actress best known for her role as Jennifer Parker in the film Back to the Future (1985).
</item 25>

<item 26>
List of How I Met Your Mother characters
Played by Britney Spears; appears in ``Ten Sessions ''and`` Everything Must Go''. Abby is Stella's receptionist. Very energetic and scatterbrained, she
developed an obsessive crush on Ted while he was pursuing Stella. Barney ended up sleeping with her. It was announced Spears would appear on the show in March
2008; most critics complimented her acting in ``Ten Sessions '', with Segel noting that she improvised a few`` really good'' lines. However, her scenes in
``Everything Must Go ''were described as`` rushed and awkward'', and her character as ``silly ''. An article in Bustle ranked her top in a list of guest stars
on How I Met Your Mother.
</item 26>

<item 27>
Pretty in Pink
Molly Ringwald as Andie Walsh Harry Dean Stanton as Jack Walsh Jon Cryer as Philip F. ``Duckie ''Dale Annie Potts as Iona James Spader as Steff McKee Andrew
McCarthy as Blane McDonough Kate Vernon as Benny Hanson Andrew Dice Clay as Bouncer Kristy Swanson as Duckette Alexa Kenin as Jena Hoeman Dweezil Zappa as Simon
Gina Gershon as Trombley
</item 27>

<item 28>
Marty McFly
Marty McFly is the youngest of three children of George McFly and Lorraine Baines-McFly. He has a brother, Dave McFly, and a sister, Linda McFly. In addition,
he has an uncle, Joey, who is serving a prison sentence in 1985 and is denied parole.
</item 28>

<item 29>
Look Who's Talking
Look Who's Talking is a 1989 American romantic comedy film written and directed by Amy Heckerling, and stars John Travolta and Kirstie Alley. Bruce Willis plays
the voice of Mollie's son, Mikey. The film features George Segal as Albert, the illegitimate father of Mikey.
</item 29>

<item 30>
Harley Quinn Smith
Smith made her acting debut in her father's film Jay and Silent Bob Strike Back, by portraying the elder Smith's usual character, Silent Bob, as a child. In
2004, she had an uncredited cameo as Tracy Colelli in the drama film Jersey Girl and two years later in the comedy film Clerks II. In 2014, she had a small role
in the thriller film Tusk, a role she reprised in 2016's Yoga Hosers. In January 2016, it was announced that Smith will play her father's character's daughter
in the half - hour comedy Hollyweed.
</item 30>

<item 31>
List of Back to the Future characters
George Douglas McFly (portrayed by Crispin Glover in Back to the Future and by Jeffrey Weissman in Back to the Future Part II and Back to the Future Part III
and voiced by Michael X. Sommers in Back to the Future: The Game) is the father of Marty, Linda and Dave from the union with his wife Lorraine Baines McFly.
Although he is one of the main characters in the first movie, George only makes cameos in Back to the Future Part II and Back to the Future Part III.
</item 31>

<item 32>
DMC DeLorean
Several special - edition DMC - 12 cars have been produced over the years, and the car is most notably featured as the time machine in the Back to the Future
film trilogy. Six DeLorean chassis were used during the production, along with one manufactured out of fiberglass for scenes where a full - size DeLorean was
needed to ``fly ''on - screen; only three of the cars still exist, with one that was destroyed at the end of Back to the Future Part III, two additional were
abandoned, and the fiberglass replica was scrapped. Universal Studios owns two of the remaining cars, occasionally putting them on display or using them for
other productions, and the last resides in a private collection after having been extensively restored. Beginning April 20, 2016, the official Back to the
Future DeLorean can be viewed at the Petersen Automotive Museum.
</item 32>

<item 33>
Sally Struthers
Sally Anne Struthers (born July 28, 1947) is an American actress, spokeswoman and activist. She played the roles of Gloria Stivic, the daughter of Archie and
Edith Bunker (played by Carroll O'Connor and Jean Stapleton) on All in the Family, for which she won two Emmy awards, and Babette on Gilmore Girls. She was the
voice of Charlene Sinclair on the ABC sitcom Dinosaurs and Rebecca Cunningham on the Disney animated series TaleSpin.
</item 33>

<item 34>
DeLorean time machine
The DeLorean time machine is a fictional automobile - based time travel device featured in the Back to the Future franchise. In the feature film series, Dr.
Emmett Brown builds a time machine based on a DeLorean DMC - 12 car, to gain insights into history and the future. Instead, he ends up using it to travel over
130 years of Hill Valley history (from 1885 to 2015) with Marty McFly to change the past for the better and to undo the negative effects of time travel. One of
the cars used in filming is on display at Universal Studios Hollywood.
</item 34>

<item 35>
Back to the Future (soundtrack)
Back to the Future: Music from the Motion Picture Soundtrack is the soundtrack album to the film of the same name. It was released on July 8, 1985 by MCA
Records. The album included two tracks culled from Alan Silvestri's compositions for the film, two tracks from Huey Lewis and the News, two songs played by the
fictional band Marvin Berry and The Starlighters, one played by Marty McFly and The Starlighters, and two pop songs that are only very briefly heard in the
background of the film.
</item 35>

<item 36>
List of Back to the Future characters
Marty (Jr.) and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
</item 36>

<item 37>
List of Back to the Future characters
The character was played by Claudia Wells in Back to the Future. However, Wells was not available to film the sequels for personal reasons, and the role was
recast to Elisabeth Shue although Wells reprised her role as Jennifer in Back to the Future: The Game as a punk rock version of her character. Consequently, the
opening scene of Back to the Future Part II was re-shot with Shue taking Wells' place, rather than using the ending of Back to the Future. In the spin - off
Back to the Future: the Animated Series, Jennifer was voiced by Cathy Cavadini.
</item 37>

<item 38>
Back to the Future
Back to the Future spent 11 weeks at number one. Gale recalled "Our second weekend was higher than our first weekend, which is indicative of great word of
mouth. National Lampoon's European Vacation came out in August and it kicked us out of number one for one week and then we were back to number one." The film
went on to gross $210.61 million in North America and $178.5 million in foreign countries, accumulating a worldwide total of $389.1 million. Back to the Future
had the fourth-highest opening weekend of 1985 and was the top-grossing film of the year. Box Office Mojo estimates that the film sold over 59 million tickets
in the United States.
</item 38>

<item 39>
Back to the Future
Back to the Future was released on July 3, 1985 and it grossed over $381 million worldwide, becoming the highest - grossing film of 1985. It won the Hugo Award
for Best Dramatic Presentation, the Saturn Award for Best Science Fiction Film, and the Academy Award for Best Sound Effects Editing. It received three Academy
Award nominations, five BAFTA nominations, and four Golden Globe nominations, including Best Motion Picture (Musical or Comedy). In 2007, the Library of
Congress selected it for preservation in the National Film Registry, and in June 2008 the American Film Institute's special AFI's 10 Top 10 designated it the
10th - best science fiction film. The film began a franchise including two sequels, Back to the Future Part II (1989) and Back to the Future Part III (1990), an
animated series, theme park ride, and several video games.
</item 39>

<item 40>
Take Your Daughter to Work Day (The Office)
Michael Scott (Steve Carell) is frustrated that Take Your Daughter to Work Day will force him to tone down his office antics. Toby Flenderson (Paul Lieberstein)
and Stanley Hudson (Leslie David Baker) bring their daughters, Sasha (Delaney Ruth Farrell) and Melissa (Jazz Raycole) respectively, Kevin Malone (Brian
Baumgartner) brings his fiancée's daughter, Abby, and Meredith Palmer (Kate Flannery) brings her son, Jake (Spencer Daniels). Pam Beesly (Jenna Fischer) is
determined to befriend one child by the end of the day. She tries with Abby, who instead takes a liking to Jim. Pam watches, clearly endeared to Jim's way with
kids. Sasha walks into Michael's office and plays with his toys, and after his jokes she is quite fond of him. Melissa develops a crush on Ryan Howard (B.J.
Novak) and asks for his number, while Kelly Kapoor (Mindy Kaling) alerts Stanley that Ryan may be up to something.
</item 40>

<item 41>
American Psycho 2
American Psycho 2 (also known as American Psycho II: All American Girl) is a 2002 American black comedy horror film and a stand-alone sequel to Mary Harron's
2000 film adaptation of "American Psycho". It is directed by Morgan J. Freeman and stars Mila Kunis as Rachael Newman, a driven criminology student who is drawn
to murder. The film also features William Shatner as her professor.
</item 41>

<item 42>
Back to the Future Part II
Back to the Future Part II is a 1989 American science - fiction adventure comedy film directed by Robert Zemeckis and written by Bob Gale. It is the sequel to
the 1985 film Back to the Future and the second installment in the Back to the Future trilogy. The film stars Michael J. Fox, Christopher Lloyd, Thomas F.
Wilson, and Lea Thompson and continues immediately following the original film. After repairing the damage to history done by his previous time travel
adventures, Marty McFly (Fox) and his friend Dr. Emmett ``Doc ''Brown (Lloyd) travel to 2015 to prevent McFly's future son from ending up imprisoned. However,
their presence allows Biff Tannen (Wilson) to steal Doc's DeLorean time machine and travel to 1955, where he alters history by making his younger self wealthy.
</item 42>

<item 43>
Liliana Mumy
Her father is actor Bill Mumy. Among his many roles, her father appeared as a child in the 1961 The Twilight Zone episode ``It's a Good Life '', and Liliana
appeared with her father, as his child, in the revival series' 2003 sequel episode`` It's Still a Good Life''. She currently voices Beth Tezuka, in the animated
web series Bravest Warriors and Leni Loud in the Nickelodeon TV series The Loud House, and has been joined by her father on some episodes of both shows.
</item 43>

<item 44>
List of Back to the Future characters
Marty Jr. and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
</item 44>

<item 45>
Sarah McLeod
Sarah McLeod (born 18 July 1971) is a New Zealand film and television actress. Her most notable role was in the Peter Jackson films The Lord of the Rings: The
Fellowship of the Ring and The Lord of the Rings: The Return of the King as Rosie Cotton, a female hobbit who marries Samwise Gamgee. Her daughter Maisy played
Rosie and Sam's baby. McLeod also co-starred in the New Zealand soap opera Shortland Street as Cindy Watson from 2008 to 2009.
</item 45>

<item 46>
Mara Wilson
Mara Elizabeth Wilson (born July 24, 1987) is an American writer and former child actress. She is known for playing Natalie Hillard in Mrs. Doubtfire (1993),
Susan Walker in Miracle on 34th Street (1994), Matilda Wormwood in Matilda (1996) and Lily Stone in Thomas and the Magic Railroad (2000). Since retiring from
film acting, Wilson has focused on writing.
</item 46>

<item 47>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 47>

<item 48>
Marty McFly
Martin Seamus ``Marty ''McFly is a fictional character and the main protagonist of the Back to the Future trilogy. He is portrayed by actor Michael J. Fox.
Marty also appears in the animated series, where he was voiced by David Kaufman. In the videogame by Telltale Games, he is voiced by A.J. Locascio; in addition,
Fox voiced Marty's future counterparts at the end of the game. In 2008, Marty McFly was selected by Empire magazine as the 12th Greatest Movie Character of All
Time.
</item 48>

<item 49>
Heather Morgan
Heather Morgan is an American actress and comedian. She was a cast member and writer on "The Dana Carvey Show", writing and performing such notable skits as
Jenny and First Ladies as Dogs, the latter being called "one of the two or three funniest things on the show" by writer and producer Robert Smigel. Morgan
wrote, produced and starred in the movie "Bark!" which was nominated for a Grand Jury Prize at the 2002 Sundance Film Festival. She is an alum of The
Groundlings.
</item 49>

<item 50>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardner, in the Netflix
Original Series Atypical.
</item 50>
=== END ITEM id=f9cf3dcacfec3d1c ===

=== ITEM id=6a32dd21cec354ec ===
Gold sentences and facts:
Sentence 0: The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010 census.
  Fact 0.0: The City of Yuma is a Home Rule Municipality.
  Fact 0.1: The City of Yuma is the most populous city in Yuma County, Colorado, United States.
  Fact 0.2: The population of the City of Yuma was 3,524 at the 2010 census.
Sentence 1: The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch Library in downtown Yuma.
  Fact 1.0: The Yuma County Library District serves the population of Yuma County, Arizona.
  Fact 1.1: The Yuma County Library District today consists of the nearly 80,000 square foot Main Library located in Yuma.
  Fact 1.2: The Yuma County Library District has branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll.
  Fact 1.3: The first Yuma Library was a Carnegie library.
  Fact 1.4: The first Yuma Library opened February 24, 1921 with 1,053 volumes and seating for 20 persons.
  Fact 1.5: The Yuma Carnegie Library is located in Sunset Park.
  Fact 1.6: The Yuma Carnegie Library underwent several expansions and renovations over the years.
  Fact 1.7: The Yuma Carnegie Library underwent a $4.2 million renovation completed in 2009.
  Fact 1.8: The Yuma Carnegie Library still operates today as the Heritage Branch Library in downtown Yuma.
Sentence 2: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career victory for Indy legend Mario Andretti (1993).
  Fact 2.0: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016.
  Fact 2.1: The race was held on Saturday night under the lights.
  Fact 2.2: Phoenix is a long-considered popular Indy car track.
  Fact 2.3: Phoenix has a rich history of open wheel races.
  Fact 2.4: A spectacular crash involving Johnny Rutherford occurred in 1980 at Phoenix.
  Fact 2.5: Mario Andretti, an Indy legend, earned his final career victory at Phoenix in 1993.
Sentence 3: Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the 50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
  Fact 3.0: Arizona is a state in the southwestern region of the United States.
  Fact 3.1: Arizona's Navajo name is Hoozdo Hahoodzo.
  Fact 3.2: Arizona's O'odham name is Alĭ ṣonak.
  Fact 3.3: Arizona is part of the Western and the Mountain states.
  Fact 3.4: Arizona is the sixth largest of the 50 states.
  Fact 3.5: Arizona is the 14th most populous of the 50 states.
  Fact 3.6: Arizona's capital and largest city is Phoenix.
  Fact 3.7: Arizona shares the Four Corners region with Utah, Colorado, and New Mexico.
  Fact 3.8: Arizona's other neighboring states are Nevada and California to the west.
  Fact 3.9: Arizona's Mexican neighbors are the states of Sonora and Baja California to the south and southwest.

Retrieved items:
<item 1>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 1>

<item 2>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 2>

<item 3>
Allen, Arizona
Allen, also known as Allen City is a ghost town in Pima County in southern Arizona. It was founded fifty miles southeast of Ajo, c. 1880. By 1886, the post
office closed and the town has been abandoned since.
</item 3>

<item 4>
Logan Gomez
Logan Gomez (born December 16, 1988) is an American race car driver from Crown Point, Indiana who most notably competed in the Firestone Indy Lights Series
(formerly the Indy Pro Series).
</item 4>

<item 5>
Yuma, Colorado
The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010
census.
</item 5>

<item 6>
Wheatland, California
Wheatland is the second-largest city by population in Yuba County, California, United States. The population was 3,456 at the 2010 census, up from 2,275 at the
2000 census. Wheatland is located southeast of Marysville.
</item 6>

<item 7>
Yuma County Library District
The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main
Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie
library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions
and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch
Library in downtown Yuma.
</item 7>

<item 8>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 8>

<item 9>
Gadsden, Arizona
Gadsden is a census-designated place (CDP) in Yuma County, Arizona, United States. The population was 953 at the 2000 census. It is part of the Yuma
Metropolitan Statistical Area.
</item 9>

<item 10>
Wichita City Carnegie Library Building
The Wichita City Carnegie Library Building located at 220 S. Main Street in Wichita, Kansas, Sedgwick County, Kansas, United States, is a Carnegie library built
in 1915. It was listed on the National Register of Historic Places in 1987. The two-story, limestone Beaux Arts building stands in the southwestern part of
Wichita's central business district, directly south of the old City Hall. Its façade orientation is west. The building measures approximately one hundred and
twenty-eight feet from north to south and eighty-three feet from east to west. After the completion of Wichita's present library in 1966, the Wichita City
Carnegie Library Building served as city offices and the municipal court until the Wichita Omnisphere and Science Center established its tenancy in 1976,
followed by changing tenants.
</item 10>
=== END ITEM id=6a32dd21cec354ec ===
