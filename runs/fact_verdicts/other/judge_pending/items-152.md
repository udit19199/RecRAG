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

This file has 3 items.

=== ITEM id=4c7e184e28e73b05 ===
Gold sentences and facts:
Sentence 0: Life of Pi is a Canadian fantasy adventure novel by Yann Martel published in 2001 . The protagonist is Piscine Molitor `` Pi '' Patel , an Indian boy from Pondicherry who explores issues of spirituality and practicality from an early age . He survives 227 days after a shipwreck while stranded on a lifeboat in the Pacific Ocean with a Bengal tiger named Richard Parker .
  Fact 0.0: Life of Pi is a Canadian fantasy adventure novel.
  Fact 0.1: Life of Pi is a novel by Yann Martel.
  Fact 0.2: Life of Pi was published in 2001.
  Fact 0.3: The protagonist of Life of Pi is Piscine Molitor 'Pi' Patel.
  Fact 0.4: Piscine Molitor 'Pi' Patel is an Indian boy from Pondicherry.
  Fact 0.5: Piscine Molitor 'Pi' Patel explores issues of spirituality and practicality from an early age.
  Fact 0.6: Pi survives 227 days after a shipwreck.
  Fact 0.7: Pi is stranded on a lifeboat in the Pacific Ocean.
  Fact 0.8: Pi is stranded on the lifeboat with a Bengal tiger named Richard Parker.

Retrieved items:
<item 1>
Life of Pi
A recurring theme throughout the novel seems to be believability . Pi at the end of the book asks the two investigators `` If you stumble at mere believability
, what are you living for ? '' According to Gordon Houser there are two main themes of the book : `` that all life is interdependent , and that we live and
breathe via belief . '' Growth through adversity ( edit ) PBS has described Martel 's story as one of `` personal growth through adversity . '' The main
character learns that `` tigers are dangerous '' at a young age when his father forces him to watch the zoo 's Royal Bengal tiger patriarch , Mahisha , devour a
live goat . Later , after he has been reduced to eking out a desperate existence on the lifeboat with the company of a fully grown tiger , Pi develops `` alpha
'' qualities as he musters the strength , will and skills he needs to survive . Inspiration ( edit ) In a 2002 interview with PBS , Martel said `` I was sort of
looking for a story , not only with a small ' s ' but sort of with a capital ' S ' -- something that would direct my life . ''
</item 1>

<item 2>
Life of Pi
wikipedia.org/w/index.php?title=Life_of_Pi&oldid=822164300 '' Categories : 2001 Canadian novels 2000s fantasy novels 1977 in fiction Novels by Yann Martel
Canadian fantasy novels Canadian magic realism novels Adventure novels Biographical novels Philosophical novels Novels about animals Novels set in India
Canadian novels adapted into plays Castaways in fiction Fictional works set in the Pacific Ocean Tigers in popular culture Metafictional novels Books about
spirituality Fiction with unreliable narrators Alfred A.
</item 2>

<item 3>
Life of Pi
The Patel Family 's discussions of the political situation refer to the Emergency period of the mid-1970s , when Indira Gandhi 's administration ruled by decree
, curtailed press freedoms , and imprisoned political opponents . Pondicherry is a former French colony in India . It does have an Indian Coffee House and
Botanical Gardens . The Botanical Garden had a zoo in 1977 but did not have any animals bigger than a deer . Munnar , the destination for the Patel family 's
vacation , is a small but popular hill station in Kerala . Madurai , also referenced in the novel , is a popular tourist and pilgrimage site in Tamil Nadu .
Characters ( edit ) Piscine Molitor `` Pi '' Patel ( edit ) He acquires layer after layer of diverse spirituality and brilliantly synthesizes it into a personal
belief system and devotional life that is breathtaking in its depth and scope . His youthful exploration into comparative religion culminates in a magnificent
epiphany of sorts . `` '' -- Phoebe Kate Foster of PopMatters Piscine Molitor Patel , known to all as just `` Pi '' , is the narrator and protagonist of the
novel .
</item 3>

<item 4>
Life of Pi
Parker names the cub Thirsty after his enthusiasm when drinking from a nearby river . The paperwork that accompanies the shipment of the two tigers to Pi 's
family 's zoo in Pondicherry states that the cub 's name is `` Richard Parker '' and the hunter 's given name is `` Thirsty '' and his surname is `` None Given
'' , due to a mix - up with the names . Pi 's father finds the story so amusing that they continue to call the tiger `` Richard Parker '' . Reception ( edit )
Brian Bethune of Maclean 's describes Life of Pi as a `` head - scratching combination of dense religious allegory , zoological lore and enthralling adventure
tale , written with warmth and grace '' . Master Plots suggested that the `` central themes of Life of Pi concern religion and human faith in God '' . Reutter
said , `` So believable is Pi 's story telling that readers will be amazed . '' Gregory Stephens added that it `` achieves something more quietly spectacular .
'' Smith stated that there was `` no bamboozlement here . ''
</item 4>

<item 5>
Life of Pi
Contents ( hide ) 1 Plot 1.1 Part one 1.2 Part two 1.3 Part three 2 Major themes 2.1 Life is a story 2.2 Growth through adversity 3 Inspiration 3.1 Richard
Parker and shipwreck narratives 3.2 Moacyr Scliar 4 Narrative structure 5 Setting 6 Characters 6.1 Piscine Molitor `` Pi '' Patel 6.2 Richard Parker 7 Reception
8 Adaptations 8.1 Illustrated edition 8.2 Film adaptation 8.3 Theatrical adaptations 9 References 10 Bibliography 11 External links Plot ( edit ) The novel
begins with a note from the author , which is an integral part of it . Unusually , the note describes entirely fictional events . It serves to establish and
enforce one of the book 's main themes : the relativity of truth . Life of Pi is subdivided into three sections : Part one ( edit ) In the first section , the
main character , by the name of Piscine Patel , an adult Canadian , reminisces about his childhood in India . His father owns a zoo in Pondicherry .
</item 5>

<item 6>
Life of Pi
He tries to understand God through the lens of each religion , and comes to recognize benefits in each one . A few years later in 1977 , during the period when
Indian Prime Minister Indira Gandhi declares `` The Emergency '' , Pi 's father decides to sell the zoo and immigrate with his wife and sons to Canada . Part
two ( edit ) The second part of the novel begins with Pi 's family aboard the Tsimtsum , a Japanese freighter that is transporting animals from their zoo to
North America . A few days out of port from Manila , the ship encounters a storm and sinks . Pi manages to escape in a small lifeboat , only to learn that the
boat also holds a spotted hyena , an injured Grant 's zebra , and an orangutan named Orange Juice . Much to the boy 's distress , the hyena kills the zebra and
then Orange Juice . A tiger has been hiding under the boat 's tarpaulin : it 's Richard Parker , who had boarded the lifeboat with ambivalent assistance from Pi
himself some time before the hyena attack . Suddenly emerging from his hideaway , Richard Parker kills and eats the hyena .
</item 6>

<item 7>
Life of Pi
Life of Pi - Wikipedia Life of Pi Jump to : navigation , search This article is about the novel by Yann Martel . For the film based on the novel and directed by
Ang Lee , see Life of Pi ( film ) . Life of Pi Life of Pi cover Author Yann Martel Original title Life of Pi Country Canada Language English Genre Fiction
Publisher Knopf Canada Publication date September 11 , 2001 ( Canada ) ISBN 0 - 676 - 97376 - 0 ( first edition , hardcover ) OCLC 46624335 Preceded by Self
Followed by Beatrice and Virgil Life of Pi is a Canadian fantasy adventure novel by Yann Martel published in 2001 . The protagonist is Piscine Molitor `` Pi ''
Patel , an Indian boy from Pondicherry who explores issues of spirituality and practicality from an early age . He survives 227 days after a shipwreck while
stranded on a lifeboat in the Pacific Ocean with a Bengal tiger named Richard Parker . The novel has sold more than ten million copies worldwide .
</item 7>

<item 8>
Life of Pi
The cook amputates the sailor 's leg for use as fishing bait , then kills the sailor himself as well as Pi 's mother for food , and soon he is killed by Pi ,
who dines on him . The investigators note parallels between the two stories . They soon conclude that the hyena symbolizes the cook , the zebra the sailor , the
orangutan Pi 's mother , and the tiger represents Pi . Pi points out that neither story can be proven and neither explains the cause of the shipwreck , so he
asks the officials which story they prefer : the one without animals or the one with animals . They eventually choose the story with the animals . Pi thanks
them and says : `` And so it goes with God . '' The investigators then leave and file a report . Major themes ( edit ) Life is a story ( edit ) Life of Pi ,
according to Yann Martel , can be summarized in three statements : `` Life is a story ... You can choose your story ... A story with God is the better story .
'' A recurring theme throughout the novel seems to be believability .
</item 8>

<item 9>
Life of Pi
The Review of Contemporary Fiction. 23 ( 1 ) . access - date = requires url = ( help ) Jump up ^ Krist , Gary ( 2002 - 07 - 07 ) . `` Taming the Tiger '' . The
New York Times . ISSN 0362 - 4331 . Retrieved 2017 - 03 - 07 . Jump up ^ `` Life of Pi author Martel hears from Obama '' . Saskatoon StarPhoenix . Winnipeg Free
Press . 8 April 2010 . Retrieved 6 September 2011 . Jump up ^ `` Life of Pi : The Illustrated Edition by Yann Martel and Tomislav Torjanac '' . The Sunday Times
. UK . 15 September 2007 . Archived from the original on 21 May 2009 . Retrieved 19 October 2010 . Jump up ^ Martel , Yann ( 15 April 2006 ) . `` A brush with
the art of Pi '' . The Sunday Times . UK . Archived from the original on 16 June 2011 .
</item 9>

<item 10>
Life of Pi
Canongate Books . 14 May 2002 . Archived from the original on 18 March 2008 . Retrieved 1 September 2010 . Jump up ^ Martel , Yann . `` How Richard Parker Came
to Get His Name '' . Amazon.com . Retrieved 1 September 2010 . Jump up ^ `` From the Author -- Yann Martel -- Powell 's Books '' . Powells.com . Archived from
the original on 14 January 2013 . Retrieved 30 December 2012 . Jump up ^ Mitgang , Herbert ( 11 July 1990 ) . `` Books of The Times ; Fleeing the Nazis With a
Jaguar That May Be Real '' . The New York Times . Retrieved 2 September 2010 . Jump up ^ Rohter , Larry ( 11 July 1990 ) . `` Tiger in a Lifeboat , Panther in a
Lifeboat : A Furor Over a Novel '' . The New York Times . Retrieved 2 September 2010 .
</item 10>

<item 11>
Life of Pi
Suddenly emerging from his hideaway , Richard Parker kills and eats the hyena . Frightened , Pi constructs a small raft out of rescue flotation devices ,
tethers it to the bow of the boat and makes it his place of retirement . He begins conditioning Richard Parker to take a submissive role by using food as a
positive reinforcer , and seasickness as a punishment mechanism , while using a whistle for signals . Soon , Pi asserts himself as the alpha animal , and is
eventually able to share the boat with his feline companion , admitting in the end that Richard Parker is the one who helped him survive his ordeal . Pi
recounts various events while adrift in the Pacific Ocean . At his lowest point , exposure renders him blind and unable to catch fish . In a state of delirium ,
he talks with a marine `` echo '' , which he initially identifies as Richard Parker having gained the ability to speak , but it turns out to be another blind
castaway , a Frenchman , who boards the lifeboat with the intention of killing and eating Pi , but is eventually killed by Richard Parker .
</item 11>

<item 12>
Life of Pi
Jump up ^ Bethune , Brian ( 13 April 2010 ) . `` The missing half of Yann Martel 's new novel : His plan for his long - awaited follow - up to ' Life of Pi '
did n't quite work out '' . Maclean 's . Retrieved 31 August 2010 . Jump up ^ Cockeram , Paul ( November 2010 ) . `` Life of Pi '' . Master Plots 4 edition : 1
-- 3 . Jump up ^ Reutter , Vicki ( 2004 ) . `` Martel , Yann . Life of Pi '' . School Library Journal . access - date = requires url = ( help ) Jump up ^
Stephens , Gregory ( 14 May 2013 ) . `` Feeding tiger , finding God : science , religion , and ' the better story ' in Life of Pi '' . 1 . 14 . Jump up ^ Smith
, Jean ( 2003 ) . `` Yann Martel . Lif eof Pi '' . The Review of Contemporary Fiction. 23 ( 1 ) .
</item 12>

<item 13>
Life of Pi
The themes of the books are also dissimilar , with Max and the Cats being an allegory for Nazism . In Life of Pi , 211 of 354 pages are devoted to Pi 's
experience in the lifeboat , compared to Max and the Cats , in which 17 of its 99 pages depict time spent in a lifeboat . Narrative structure ( edit ) According
to the reviewer Peter Yan , ' Life of Pi ' is told from two alternating points of view , the main character Pi in a flashback and Yann Martel himself , who is
the `` visiting writer '' ( Martel 101 ) interviewing Pi many years after the tiger in the boat story . This technique of the intrusive narrator adds the
documentary realism to the book , setting up , like a musical counter-point , the myth - making , unreliable narrator , Pi . The reader is left to ponder at the
end whether Pi 's story is an allegory of another set of parallel events . Setting ( edit ) The novel is a work of fiction set in the summer of 1977 that draws
on places and historical events in India .
</item 13>

<item 14>
Life of Pi
At the 85th Academy Awards it won four awards from eleven nominations , including Best Director . Theatrical adaptations ( edit ) This novel has also been
adapted as a play by Keith Robinson , artistic director of the youth - oriented Twisting Yarn Theatre Company . Andy Rashleigh wrote the adaptation , which was
directed by Keith Robinson . The premier / original cast contained only six actors -- Tony Hasnath ( Pi ) , Taresh Solanki ( Richard Parker ) , Melody Brown (
Mother ) , Conor Alexander ( Father ) , Sanjay Shalat ( Brother ) and Mark Pearce ( Uncle ) . The play was produced at the Alhambra Theatre in Bradford ,
England , in 2003 . The company toured England and Ireland with the play in 2004 and 2007 . Keith Robinson also directed a second version of the play . He
brought some of his company to work with students of the BA ( Hons ) Drama , Applied Theatre and Education Course at the Central School of Speech and Drama .
The joint production was performed at the Minack Theatre , in Cornwall , England , in late June 2008 . It was well received by the press and community .
</item 14>

<item 15>
Life of Pi
`` The Life of Pi '' . The Christian Century . 120 ( 3 ) : 34 + . Retrieved 5 June 2013 . ^ Jump up to : `` Life of Pi ' Author Reveals to PBS ... org That The
Inspiration For His Best - Selling Book And Now Hit Film Came From A Little Known Book About A Shipwrecked German Boy '' . Retrieved 15 May 2013 . Jump up ^
Martel , Yann ( 11 November 2002 ) . `` Conversation : Life of PI '' . PBS NewsHour ( Interview ) . Interview with Ray Suarez . PBS . Retrieved 16 January 2015
. Jump up ^ Martel , Yann ( 27 October 2002 ) . `` Triumph of a castaway adrift in the sea of his imagination '' . The Sunday Times . UK . Retrieved 19 October
2010 . Jump up ^ Oldsaltblog.com Jump up ^ `` Yann Martel on tigers , cannibals and Edgar Alan Poe '' . Canongate Books . 14 May 2002 .
</item 15>

<item 16>
Life of Pi
He spoke of being lonely and needing direction in his life , and found that writing the novel met this need . Richard Parker and shipwreck narratives ( edit )
The name of Martel 's tiger , Richard Parker , was inspired by a character in Edgar Allan Poe 's nautical adventure novel The Narrative of Arthur Gordon Pym of
Nantucket ( 1838 ) . In this book , Richard Parker is a mutineer who is stranded and eventually cannibalized on the hull of an overturned ship ( and there is a
dog aboard who is named Tiger ) . The author also had in mind another occurrence of the name , in the famous legal case R v Dudley and Stephens ( 1884 ) where a
shipwreck again results in the cannibalism of a cabin boy named Richard Parker , this time in a lifeboat . A third Richard Parker drowned in the sinking of the
Francis Spaight in 1846 , described by author Jack London , and later the cabin boy ( not Richard Parker ) was cannibalized . Having read about these events ,
Yann Martel thought , `` So many victimized Richard Parkers had to mean something . ''
</item 16>

<item 17>
Life of Pi
He was named after a swimming pool in Paris , despite the fact that neither his mother nor his father particularly liked swimming . The story is told as a
narrative from the perspective of a middle - aged Pi , now married with his own family , and living in Canada . At the time of main events of the story , he is
sixteen years old . He recounts the story of his life and his 227 - day journey on a lifeboat when his ship sinks in the middle of the Pacific Ocean during a
voyage to North America . Richard Parker ( edit ) A Bengal tiger Richard Parker is a royal Bengal tiger who is stranded on the lifeboat with Pi when the ship
sinks . Richard Parker lives on the lifeboat with Pi and is kept alive with the food and water Pi delivers . Richard Parker develops a relationship with Pi that
allows them to coexist in their struggle . In the novel , a hunter named Richard Parker is hired to kill a panther thought to have killed seven people within
two months . Instead , he accidentally immobilizes a female Bengal tiger with tranquilizer darts while her cub escapes hiding in a bush . Parker names the cub
Thirsty after his enthusiasm when drinking from a nearby river .
</item 17>

<item 18>
Life of Pi
His father owns a zoo in Pondicherry . The livelihood provides the family with a relatively affluent lifestyle and some understanding of animal psychology . The
narrator describes how he acquired his full name , Piscine Molitor Patel , as a tribute to the swimming pool in France . After hearing schoolmates tease him by
transforming the first name into `` Pissing '' , he establishes the short form of his name as `` Pi '' when he starts secondary school . The name , he says ,
pays tribute to the irrational number which is the ratio of the circumference of a circle to its diameter . In recounting his experiences , Pi describes several
other unusual situations involving proper names : two visitors to the zoo , one a devout Muslim , and the other a committed atheist , bear identical names ; and
a 450 - pound tiger at the zoo bears the name Richard Parker as the result of a clerical error , in which human and animal names were reversed . Pi is raised as
a Hindu who practices vegetarianism . At the age of fourteen , he investigates Christianity and Islam , and decides to become an adherent of all three religions
, much to his parents ' dismay , saying he `` just wants to love God . ''
</item 18>

<item 19>
Life of Pi
Some time later , Pi 's boat comes ashore on a floating island network of algae and inhabited by hundreds of thousands of meerkats . Soon , Pi and Richard
Parker regain strength , but the boy 's discovery of the carnivorous nature of the island 's plant life forces him to return to the ocean . Two hundred and
twenty - seven days after the ship 's sinking , the lifeboat washes onto a beach in Mexico , after which Richard Parker disappears into the nearby jungle
without looking back , leaving Pi heartbroken at the abrupt farewell . Part three ( edit ) The third part of the novel describes a conversation between Pi and
two officials from the Japanese Ministry of Transport , who are conducting an inquiry into the shipwreck . They meet him at the hospital in Mexico where he is
recovering . Pi tells them his tale , but the officials reject it as unbelievable . Pi then offers them a second story in which he is adrift on a lifeboat not
with zoo animals , but with the ship 's cook , a Taiwanese sailor with a broken leg , and his own mother .
</item 19>

<item 20>
Life of Pi
Smith stated that there was `` no bamboozlement here . '' Gary Krist of The New York Times praised the book , but added that at times Martel `` pushes the
didactic agenda of his story too hard . '' In 2010 , U.S. President Barack Obama wrote a letter directly to Martel , describing Life of Pi as `` an elegant
proof of God , and the power of storytelling . '' Adaptations ( edit ) Illustrated edition ( edit ) In October 2005 , a worldwide competition was launched to
find an artist to illustrate Life of Pi . The competition was run by Scottish publisher Canongate Books and UK newspaper The Times , as well as Australian
newspaper The Age and Canadian newspaper The Globe and Mail . Croatian artist Tomislav Torjanac was chosen as the illustrator for the new edition , which was
published in September 2007 . Film adaptation ( edit ) Main article : Life of Pi ( film ) A 2012 adaptation directed by Ang Lee and based on an adapted
screenplay by David Magee was given a wide release in the United States on 21 November 2012 .
</item 20>
=== END ITEM id=4c7e184e28e73b05 ===

=== ITEM id=f22ed7d2420374ed ===
Gold sentences and facts:
Sentence 0: David Ross Lederman (December 12, 1894 – August 24, 1972) was an American film director noted for his Western/action/adventure films of the 1930s and 1940s.
  Fact 0.0: David Ross Lederman was born December 12, 1894.
  Fact 0.1: David Ross Lederman died August 24, 1972.
  Fact 0.2: David Ross Lederman was an American film director.
  Fact 0.3: David Ross Lederman was noted for his Western, action, and adventure films of the 1930s and 1940s.
Sentence 1: Stefan Ruzowitzky (born 25 December 1961) is an Austrian film director and screenwriter.
  Fact 1.0: Stefan Ruzowitzky was born 25 December 1961.
  Fact 1.1: Stefan Ruzowitzky is an Austrian film director.
  Fact 1.2: Stefan Ruzowitzky is an Austrian screenwriter.

Retrieved items:
<item 1>
Rolf M. Zinkernagel
Rolf Martin Zinkernagel {'1': ", '2': ", '3': ", '4': "} (born January 6, 1944 in Riehen, Basel-Stadt, Switzerland) is Professor of Experimental Immunology at
the University of Zurich.

 He was awarded the Nobel Prize in Physiology or Medicine in 1996 for the discovery of how the immune system recognizes virus-infected cells.
</item 1>

<item 2>
The Inheritors (1998 film)
The Inheritors (original German title "Die Siebtelbauern" – "The Seventh-Part Farmers") is a 1998 Austrian-German film directed by Stefan Ruzowitzky.

 It stars Simon Schwarz and Sophie Rois and has won numerous awards.

 The film was selected as the Austrian entry for the Best Foreign Language Film at the 71st Academy Awards, but was not accepted as a nominee.
</item 2>

<item 3>
Thom Eberhardt
Thom Eberhardt (born March 7, 1947) is an American film director, producer and screenwriter.

 Eberhardt has won two awards and two nominations.

 He is most noted for his work on "Captain Ron", "Honey, I Blew Up the Kid", and the cult classic "Night of the Comet".
</item 3>

<item 4>
The Counterfeiters (2007 film)
The Counterfeiters (German: "Die Fälscher" ) is a 2007 Austrian-German drama film written and directed by Stefan Ruzowitzky.

 It fictionalizes Operation Bernhard, a secret plan by Nazi Germany during World War II to destabilize the United Kingdom by flooding its economy with forged
Bank of England pound notes.

 The film centres on a Jewish counterfeiter, Salomon 'Sally' Sorowitsch, who is coerced into assisting the operation at the Sachsenhausen concentration camp.
</item 4>

<item 5>
Elem Klimov
Elem Germanovich Klimov (Russian: Эле́м Ге́рманович Кли́мов ; 9 July 1933 – 26 October 2003) was a Soviet Russian film director.

 He studied at VGIK, and was married to film director Larisa Shepitko.

 Klimov is best known in the West for his final film, 1985's "Come and See" ("Иди и смотри"), which follows a teenage boy in German-occupied Belarus during the
German-Soviet War and is often considered one of the greatest war films ever made.

 He also directed dark comedies, children's movies, and historical pictures.
</item 5>

<item 6>
Willi Forst
Willi Forst, born Wilhelm Anton Frohs (7 April 1903 – 11 August 1980) was an Austrian actor, screenwriter, film director, film producer and singer.

 As a debonair actor he was a darling of the German-speaking film audiences, as a director, one of the most significant makers of the Viennese period musical
melodramas and comedies of the 1930s known as "Wiener Filme".

 From the mid-1930s he also recorded many records, largely of sentimental Viennese songs, for the Odeon Records label owned by Carl Lindström AG.
</item 6>

<item 7>
Lev Kuleshov
Lev Vladimirovich Kuleshov (Russian: Лев Влади́мирович Кулешо́в ; 13 January [O.S. 1 January] 1899 – 29 March 1970) was a Russian and Soviet filmmaker and film
theorist, one of the founders of the world's first film school, the Moscow Film School.

 He was given the title People's Artist of the RSFSR in 1969.

 He was intimately involved in development of the style of film making known as Soviet montage, especially it's psychological underpinning, including the use of
editing and the cut to emotionally influence the audience, a principle known as the Kuleshov effect.

 He also developed the theory of creative geography, which is the use of the action around a cut to connect otherwise disparate settings into a cohesive
narrative.
</item 7>

<item 8>
Stefan Ruzowitzky
Stefan Ruzowitzky (born 25 December 1961) is an Austrian film director and screenwriter.
</item 8>

<item 9>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 9>

<item 10>
Arthur Lubin
Arthur Lubin (July 25, 1898 – May 12, 1995) was an American film director and producer who directed several "Abbott & Costello" films, "Phantom of the Opera"
(1943), the "Francis the Talking Mule" series and created the talking-horse TV series "Mister Ed".

 A prominent director for Universal Pictures in the 1940s and 1950s, he is perhaps best known today as the man who gave Clint Eastwood his first contract in
film.
</item 10>

<item 11>
Anatomy 2
Anatomy 2 (German: "Anatomie 2" ) is a 2003 German thriller film written and directed by Stefan Ruzowitzky.

 It's the sequel to the 2000 film "Anatomy", that starred Franka Potente.

 The story moves to Berlin for this film.
</item 11>

<item 12>
D. Ross Lederman
David Ross Lederman (December 12, 1894 – August 24, 1972) was an American film director noted for his Western/action/adventure films of the 1930s and 1940s.
</item 12>

<item 13>
Brian Ralston
Brian Ralston (born April 12, 1974) is a composer and musician living in Los Angeles.

 Ralston is a graduate of the University of Arizona and the USC Thornton School of Music Scoring for Motion Pictures and Television program.

 Brian's latest film is the 2017 drama Rose starring Cybill Shepherd, James Brolin and Pam Grier.

 In 2012 he scored the 20th Century Fox inspirational sports film Crooked Arrows, starring Brandon Routh, directed by Steve Rash.

 He has also composed music for the television series "Angel" (Season 4) and scores to the theatrical motion pictures "9/Tenths", directed by Bob Degus
("Pleasantville") starring Gabrielle Anwar, Henry Ian Cusick and Dave Ortiz, the Magnolia Pictures teen heist movie Graduation directed by Mike Mayer and
starring Adam Arkin, Shannon Lucio, Chris Marquette, Riley Smith and Chris Lowell, and the dramatic feature Don't Fade Away directed by Luke Kasdan, starring
Beau Bridges, Mischa Barton and Ryan Kwanten.
</item 13>

<item 14>
Sonya Yoncheva
Sonya Yoncheva (Bulgarian: Соня Йончева, born 25 December 1981) is a Bulgarian operatic soprano.
</item 14>

<item 15>
John Steiner
John Steiner (born 7 January 1941 in Chester, Cheshire) is an English actor.

 Tall, thin and gaunt, Steiner attended the Royal Academy of Dramatic Arts and worked for a few years at the BBC.

 Steiner featured in a lead role in a television production of "Design for Living" by Noël Coward.

 Later he found further work primarily in films including "Marat/Sade" (1967), and the original "Bedazzled" (1967) with Peter Cook and Dudley Moore.

 In 1969, Steiner was hired to play a part in the spaghetti western "Tepepa", and also appeared opposite Franco Nero in "White Fang", directed by Lucio Fulci.
</item 15>

<item 16>
Howard Rosenman
Howard Rosenman (born February 1, 1945), also known as Zvi Howard Rosenman, is an American producer and motion picture executive.

 He specializes in producing romantic comedy films and documentary films.

 Some of his most popular productions include "Father of the Bride" (1991) starring Steve Martin and Diane Keaton, Joss Whedon's "Buffy the Vampire Slayer"
(1992) and "The Family Man" (2000) starring Nicolas Cage.

 Rosenman's documentary film "" won the Peabody Award and the 1990 Academy Award for Best Documentary Feature; his film "The Celluloid Closet" also won the
Peabody Award.
</item 16>

<item 17>
Shadows of the Night (film)
Shadows of the Night is a 1928 American drama silent film directed by D. Ross Lederman and written by Robert E. Hopkins and D. Ross Lederman.

 The film stars Flash the Dog, Lawrence Gray, Louise Lorraine, Warner Richmond and Tom Dugan.

 It was released on October 26, 1928, by Metro-Goldwyn-Mayer.
</item 17>

<item 18>
Devid Striesow
Devid Striesow (born 1 October 1973 in Bergen auf Rügen) is a German actor.

 He starred as "Sturmbannführer Herzog" (Bernhard Krüger) in Stefan Ruzowitzky's 2007 film "The Counterfeiters", which was awarded the Academy Award for Best
Foreign Language Film for that year.
</item 18>

<item 19>
Javier Frana
Javier Alberto Frana (born 25 December 1966) is a former tennis player from Argentina and current tennis commentator for ESPN Latin America.
</item 19>

<item 20>
Anatomy (film)
Anatomy (German: "Anatomie" ) is a 2000 German horror film written and directed by Stefan Ruzowitzky that stars Franka Potente.

 A sequel, "Anatomy 2" ("Anatomie 2") was released in 2003.

 The film was a box-office success in Germany, and Columbia Pictures released the film's English-dubbed version in the United States theatrically.
</item 20>
=== END ITEM id=f22ed7d2420374ed ===

=== ITEM id=9112fe71ae8d7872 ===
Gold sentences and facts:
Sentence 0: A justice of the peace ( JP ) is a judicial officer , of a lower or puisne court , elected or appointed by means of a commission ( letters patent ) to keep the peace . In past centuries the term commissioner of the peace was often used with the same meaning . Depending on the jurisdiction , such justices dispense summary justice or merely deal with local administrative applications in common law jurisdictions . Justices of the peace are appointed or elected from the citizens of the jurisdiction in which they serve , and are ( or were ) usually not required to have any formal legal education in order to qualify for the office . Some jurisdictions have varying forms of training for JPs .
  Fact 0.0: A justice of the peace (JP) is a judicial officer.
  Fact 0.1: A justice of the peace is a judicial officer of a lower or puisne court.
  Fact 0.2: A justice of the peace is elected or appointed by means of a commission (letters patent).
  Fact 0.3: A justice of the peace is elected or appointed to keep the peace.
  Fact 0.4: In past centuries the term commissioner of the peace was often used with the same meaning as justice of the peace.
  Fact 0.5: Depending on the jurisdiction, justices of the peace dispense summary justice.
  Fact 0.6: Depending on the jurisdiction, justices of the peace merely deal with local administrative applications in common law jurisdictions.
  Fact 0.7: Justices of the peace are appointed or elected from the citizens of the jurisdiction in which they serve.
  Fact 0.8: Justices of the peace are (or were) usually not required to have any formal legal education in order to qualify for the office.
  Fact 0.9: Some jurisdictions have varying forms of training for justices of the peace.

Retrieved items:
<item 1>
Justice of the peace
Their judicial powers were replaced by full - time , legally qualified district justices ( now called district judges ) and their quasi-judicial powers by lay
Peace Commissioners . Peace commissioners may sign statutory declarations , and may issue summons and search warrants to the Garda Síochána ( Irish police ) . A
Peace Commissioner can not sign an Affidavit , in Ireland that function is performed by a Commissioner for Oaths . Jamaica ( edit ) A justice of the peace ( JP
) , according to the Ministry of Justice , is a person of unquestionable integrity who seeks to promote and protect the rights of the individual and helps to
provide justice to persons in a particular community . Additionally , the JP serves as a justice in petty court sessions , attends juvenile court sessions ,
issues summonses , considers applications for bail , explains and signs legal documents , sits on licensing panels , and gives counsel / advice . Any Jamaican
citizen that can speak and write English is eligible to become a JP . Any club / organisation / citizen can recommend someone to become JP for a community . JPs
are chosen under the Governor - General 's discretion .
</item 1>

<item 2>
Justice of the peace
This was the case in the Tati Concessions Land , a gold - mining concession ( territory ) in the Matabele kingdom , until its annexation by the British
Bechuanaland protectorate . See also : Magistrates ' court ( Russia ) Modern use ( edit ) Australia ( edit ) A justice of the peace in Australia is typically
someone of good stature in the community who is authorised to witness and sign statutory declarations and affidavits and to certify copies of original documents
. Criteria for appointment vary widely , depending on the state . Queensland ( edit ) In the state of Queensland , a `` justice of the peace ( qualified ) ''
has the additional powers to issue search warrants and arrest warrants and , in conjunction with another justice of the peace ( qualified ) constitute a
magistrates ' court for exercising powers to remand defendants in custody , grant bail , and adjourn court hearings . Some justices are appointed as justice of
the peace ( magistrates ' court ) , usually in remote aboriginal communities , to perform many of the functions that might otherwise fall to a stipendiary
magistrate .
</item 2>

<item 3>
Justice of the peace
Retrieved 9 December 2010 . Jump up ^ UK Parliament . District Courts ( Scotland ) Act 1975 as amended ( see also enacted form ) , from legislation.gov.uk .
Jump up ^ UK Parliament . Civic Government ( Scotland ) Act 1982 as amended ( see also enacted form ) , from legislation.gov.uk . Jump up ^ `` Justices of the
Peace - Judicial Office Holders - About the Judiciary - Judiciary of Scotland '' . www.scotland-judiciary.org.uk . Judicial Office for Scotland . 2017 .
Retrieved 3 April 2017 . Jump up ^ Scottish Parliament . Criminal Proceedings etc . ( Reform ) ( Scotland ) Act 2007 as amended ( see also enacted form ) , from
legislation.gov.uk. `` The Scottish Ministers may by order establish courts of summary criminal jurisdiction to be known as justice of the peace courts . ''
Jump up ^ `` What happens at a Scottish criminal court case - mygov. scot '' . www. mygov. scot . Scottish Government . 13 April 2017 . Retrieved 18 April 2017
.
</item 3>

<item 4>
Justice of the peace
Administrative justice of the peace are court officers appointed by the Minister of Justice , and perform duties such as receiving criminal informations and
issuing warrants . Presiding justice of the peace are appointed by commission under the Great Seal , and can try some criminal matters and issue warrants . They
are appointed from advocates of at least ten years ' standing and serve full - time until the age of 70 . Yukon ( edit ) In Yukon , justices of the peace are
lay officers of the court . They sit in the Justice of the Peace Court , which is part of the Territorial Court of Yukon . Hong Kong ( edit ) In Hong Kong , the
historical functions of justices of the peace have been replaced by full - time , legally qualified magistrates . Nowadays , justices of the peace are
essentially titles of honour given by the Government to community leaders , and to certain officials while they are in their terms of offices . They have no
judicial functions , and their main duties include visiting prisons , institutions for young offenders and drug addicts , psychiatric hospitals , remand homes ,
places of refuge , reception and detention centres , administering statutory declarations , and serving as members of advisory panels .
</item 4>

<item 5>
Justice of the peace
They are nominated for office by local Members of Parliament and appointed by the Governor General . Appointment is for life and a JP must take the Oath of
Allegiance and the Judicial Oath . Pakistan ( edit ) Sections 22 , 22 - A and 22 - B of the Code of Criminal Procedure Code , 1898 provide for the appointment
of justices of the peace by the provincial governments , their powers and duties respectively . However , seldom are justices of the peace appointed in Pakistan
outside the judiciary . Session and additional session judges act as ex-officio justices of the peace as per Section 25 of the Code of Criminal Procedure , 1898
. An Ex-officio Justice of the Peace may issue appropriate directions to the police authorities concerned on a complaint regarding - ( i ) non-registration of a
criminal case ; ( ii ) transfer of investigation from one police officer to another ; and ( iii ) neglect , failure or excess committed by a police authority in
relation to its functions and duties . Such functions being quasi-judicial in nature could not be termed as executive , administrative or ministerial.
</item 5>

<item 6>
Justice of the peace
JPs , who are also volunteers , are selected through an extensive interview , written exam and practical testing . They are recommended by the state attorney -
general and appointed by the governor - in - council , and it is their job to authorise and witness statutory declarations and affidavits within the state of
Victoria . There are currently around 4,800 JPs serving in all areas of the state . Bail justices ( edit ) The role of a bail justice is to hear bail
applications ( under the Bail Act 1977 ) and to hear applications for interim accommodation orders for children ( under the Children and Young Persons Act 1989
) within Victoria . Bail justices , once appointed , may remain in their role until they turn 70 years of age ( although they must be under 65 at the time of
their appointment ) . They are often required to attend call outs and rule on bail applications or protection applications for children in danger on weekends
and late at night when the courts are closed , but they can also witness Victorian statutory declarations and affidavits . Candidates must successfully complete
a three - day training course run by the Department of Justice .
</item 6>

<item 7>
Justice of the peace
Justice of the peace - wikipedia Justice of the peace Jump to : navigation , search This article needs additional citations for verification . Please help
improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( January 2017 ) ( Learn how and when to
remove this template message ) Taos County , New Mexico . Justice of the Peace Montoyo hears a minor case . ( 1941 ) A justice of the peace ( JP ) is a judicial
officer , of a lower or puisne court , elected or appointed by means of a commission ( letters patent ) to keep the peace . In past centuries the term
commissioner of the peace was often used with the same meaning . Depending on the jurisdiction , such justices dispense summary justice or merely deal with
local administrative applications in common law jurisdictions . Justices of the peace are appointed or elected from the citizens of the jurisdiction in which
they serve , and are ( or were ) usually not required to have any formal legal education in order to qualify for the office . Some jurisdictions have varying
forms of training for JPs . Contents ( hide ) 1 History 2 Modern use 2.1 Australia 2.1.
</item 7>

<item 8>
Justice of the peace
Justices of the peace are elected every two years to these partisan offices . Massachusetts , Connecticut , Vermont ( edit ) Justices of the peace in the
Commonwealth of Massachusetts are often called on to perform marriages and , especially same - sex marriages , which certain religious officials are not willing
to oversee . Justices of the peace in Connecticut can preside over same - sex marriages . Unlike Massachusetts , Connecticut JPs are not penalized for refusing
to perform such ceremonies . Justices of the peace in Connecticut , Massachusetts , and Vermont have the same general oath - giving powers as a notary public .
Louisiana Are elected to serve six year terms as the judicial authority of a ward or district . Have jurisdiction in civil matters when the amount in dispute
does not exceed $5,000 . Do not have jurisdiction when a title to real estate is involved , when the state or any political subdivision is a defendant , or in
successions or probate matters . Can perform marriage ceremonies Minnesota ( edit ) In Minnesota , the history of justices of the peace dates back hundreds of
years to a time when they were considered to be some of the most powerful officials in terms of the authority that they had to influence change in a community .
</item 8>

<item 9>
Justice of the peace
Belgium ( edit ) In Belgium , the justice of the peace ( French : juge de paix , Dutch : vrederechter ) is a law - trained judge who sits the lowest Court of
record with original jurisdiction over small claims ( less than € 2500 ) matters of civil , commercial , and family law , including : tenancy and lease disputes
, neighborhood disputes ( party structures , trespassing , noise pollution ) , apartment buildings , small deceased estates , alimony , guardianships & adoption
, and the commitment of mental patients and oversight of their care . Litigants may opt either for conciliation or trial . Lawyers may act as locum tenens JPs .
Canada ( edit ) In Canada , justices of the peace play a role in the administration of justice at the provincial level . Justices are generally appointed by the
lieutenant governors of Canada 's provinces , and by the commissioners of Canada 's territories , on the advice of their relevant premier or Attorney General .
</item 9>

<item 10>
Justice of the peace
Additionally , the Justice Court hears cases involving county ordinances ( ordinances enacted by the board of supervisors that apply only to unincorporated
areas ) , civil lawsuits up to a limit of $10,000 , small claims cases up to $2,500 , and issues evictions , called writs of restitution ( after a forcible
detainer or special detainer action ( eviction ) being successfully completed by a landlord ) . Justices of the peace , also called JPs , or Judges of the
Justice Court , are elected in partisan elections for four - year terms from specific districts called precincts . They have the same authority and
responsibility as all other judges in the state with respect to performing marriages , administrating oaths , adhering to the code of judicial conduct , and all
aspects of justice administration . However , Arizona law does not require justices of the peace to be lawyers . Many justices of the peace are not legally
trained , although all are required by the Arizona Supreme Court to complete a course at the Arizona Judicial College . As with JPs , municipal judges in
Arizona are not required to be lawyers . Arkansas ( edit ) This section does not cite any sources .
</item 10>

<item 11>
Justice of the peace
A JP has contempt power of $100 and up to 3 days in jail per occurrence . A JP is also authorized to perform marriage ceremonies . Replacement with other courts
( edit ) In many states , the office of justice of the peace has been abolished or transferred to another court , such as the magistrate court . In larger
cities , cases may be heard in a municipal court which has jurisdiction only within that city . Most efforts to abolish the office of justice of the peace have
been led by the American Bar Association , which views non-lawyer judges as no longer necessary , as there are now far more persons with formal legal education
than in the past when justices of the peace were first used . California formerly had justice of the peace courts staffed by lay judges , but began phasing them
out after a landmark 1974 decision in which the Supreme Court of California unanimously held that it was a violation of federal due process ( under the
Fourteenth Amendment to the U.S. Constitution ) to allow a non-lawyer to preside over a criminal trial which could result in incarceration of the defendant .
</item 11>

<item 12>
Justice of the peace
JPs are chosen under the Governor - General 's discretion . Malaysia ( edit ) In Malaysia , justices of the peace have largely been replaced in magistrates '
courts by legally qualified ( first - class ) stipendiary magistrates . However , state governments continue to appoint justices of the peace as honours . In
2004 , some associations of justices of the peace pressed the federal government to allow justices of the peace to sit as second - class magistrates in order to
reduce the backlog of cases in the courts . New Zealand ( edit ) A Justice of the Peace in New Zealand is someone of good stature in the community who is
authorized to witness and sign statutory declarations and affidavits as well as certify documents . They may also perform citizenship ceremonies and act as a
Visiting Justice in prisons the function of which is to record a prisoner 's grievance and decide on its validity . They have certain powers to issue search
warrants , and ( in conjunction with another justice of the peace ) may try minor criminal trials in the district court and exercise powers to remand defendants
in custody , grant bail , and adjourn court hearings .
</item 12>

<item 13>
Justice of the peace
Arkansas ( edit ) This section does not cite any sources . Please help improve this section by adding citations to reliable sources . Unsourced material may be
challenged and removed . ( April 2013 ) ( Learn how and when to remove this template message ) In Arkansas , a justice of the peace is an elected official
equivalent to a county commissioner or county supervisor in some other states . Arkansas JPs sit on a county quorum court , composed of 9 , 11 , 13 or 15 JPs .
The quorum court is a part - time body , elected from single - member districts , that has overall responsibility for county affairs . Among their
responsibilities are passing the budget , creating new ordinances ( at the misdemeanor level ) , setting property tax millage levels , and working with other
elected officials . The full - time elected county administrator , who presides over the quorum court , is the county judge . Neither JPs nor the county judge
have any judicial authority , though they do have the power to preside over civil marriages . Justices of the peace are elected every two years to these
partisan offices .
</item 13>

<item 14>
Justice of the peace
Trials of criminal matters involving traffic violations and class C misdemeanors punishable by fine only . Pre-trial motion dockets and show cause hearings are
held , and all discovery must be approved by the Judge in advance in civil cases . All criminal matters are controlled by the rules of criminal procedure and
evidence . A much more restricted and smaller set of rules apply in civil matters unless in the Judges discretion , it is believed to be in the best interests
of justice to apply the standard rules of evidence and procedure . The court has the exclusive jurisdiction of evictions . A Texas JP Judge will also magistrate
prisoners and set bail . The Judge will hear juvenile violations such as truancy , and underage drinking and smoking . Warrants of Arrest , Alias , Search and
Capias Profine are issued . Protective Orders can issue and result in jail time if violated . Several administrative matters are heard including the finding of
a Dangerous Dog , Occupational Drivers License and tow hearings . Many writs are issued such as writs of re-entry to apartments , possession of realty and to
reinstate utilities a landlord may have turned off .
</item 14>

<item 15>
Justice of the peace
( PLD 2016 Supreme Court 581 ) It is pertinent to note however , as many academics have pointed out , that there is great utility in the appointment of such
justices especially in rural areas where enmity between rival groups can lead to the inability of registration of cognizable offences and biased judicial
proceedings . Singapore ( edit ) A justice of the peace in Singapore derives his powers from statute law . He is appointed by the President of the Republic of
Singapore , under the provisions of section 11 ( l ) of the Subordinate Courts Act ( Cap. 321 ) . The President may revoke the appointment of any justice of the
peace . A newly appointed justice of the peace is required by section 17 of the Subordinate Courts Act , to take the oath of office and allegiance as set out in
the schedule to the Subordinate Courts Act , before exercising the functions of his office . In their role , JPs serve as visiting justices of Singapore prisons
, mediators or referees in the subordinate courts . They may also solemnise marriages in the Registry of Marriages or perform the duties of the magistrate
conferred on them by any written law .
</item 15>

<item 16>
Justice of the peace
Until the Courts Act 2003 came into force , magistrates were tied to a particular area ( see magistrates ' courts committee , commission area , petty sessions
area ) . This has now been changed such that they are assigned to local justice areas , but less strongly . The Courts Act provides the current framework for
appointment of the justices , which is done by the Lord Chancellor in the name of sovereign . Justices can also be removed by the same mechanism . District
judges ( magistrates ' court ) -- previously known as stipendiary magistrates -- must have a seven years ' general legal qualification , and are appointed by
the sovereign on the advice of the Lord Chancellor . Before 1714 , magistrates were liable to be approached at any time and in any place by people legally
recognised as paupers , appealing for aid if parish authorities refused to provide any . It was relatively common for these magistrates to write out , on the
spot , an order requiring aid to be granted . Scotland ( edit ) See also : Judiciary of Scotland Within the Scottish legal system justices of the peace are lay
magistrates who currently sit in the justice of the peace courts .
</item 16>

<item 17>
Justice of the peace
Candidates must successfully complete a three - day training course run by the Department of Justice . Bail justices , who are also volunteers , also have some
limited powers under federal legislation , including the power to conduct interstate extradition hearings and extending question time for federal police . Bail
Justices may use the post-nominals BJ after their names . New South Wales ( edit ) The most common functions performed by a justice of the peace in New South
Wales are to witness the signing of a statutory declaration , witness the signing of an affidavit and certify that a copy of an original document is a true copy
. JPs are appointed by the Governor of New South Wales for five - year terms . They are volunteers , who come from all walks of life and all sections of the
community . JPs are people who are trusted to be honest , careful and impartial when performing the functions of a JP . They must not charge a fee or accept a
gift for providing JP services , tell people what to write in a statutory declaration or affidavit or write it for them or give them legal advice . Ways to find
a JP in New South Wales include : 1 . Search the JP Public Register .
</item 17>

<item 18>
Justice of the peace
The South Australian Attorney - General has set up a web site to locate justices of the peace . The majority of metropolitan and many regional Councils ( Local
Government authorities ) have a rotational justice of the peace in residence at nominated times . Western Australia ( edit ) Justices of the peace in Western
Australia are appointed by the Governor who authorises them to carry out a wide range of official administrative and judicial duties in the community . As well
as presiding in the Magistrates Court , justices of the peace are regularly called upon by the WA Police to sign search warrants and authorise the issuing of
summonses . The administrative tasks include witnessing affidavits and documents such as wills and statutory declarations . ' Visiting justices ' are a special
group of justices of the peace , appointed to preside over cases within the prison system .
</item 18>

<item 19>
Justice of the peace
The court specifically recognized that in the aftermath of Gideon v. Wainwright ( 1963 ) , it made no sense to allow a case to be tried before a layperson
incapable of understanding the legal arguments of the attorney to whom the defendant was entitled under Gideon . The remaining justice courts ( as well as
municipal courts ) were eliminated by the passage of Proposition 220 in June 1998 , which merged all lower courts within the state judicial branch into the
superior courts ( the courts of general jurisdiction ) . Under current California law , all California judges must be licensed attorneys . Notably , the Supreme
Court of the United States sharply disagreed with California 's analysis of the Fourteenth Amendment in the landmark case of North v. Russell , 427 U.S. 328 (
1976 ) , in which the court held that Kentucky 's use of nonlawyer judges in its police courts was not a violation of the Fourteenth Amendment guarantees of due
process and equal protection of the laws .
</item 19>

<item 20>
Justice of the peace
United states ( edit ) In some US states , the justice of the peace is a judge of a court of limited jurisdiction , a magistrate , or a quasi-judicial official
with certain statutory or common law magisterial powers . Some states have special qualifications or unique features for the office . The justice of the peace
typically presides over a court that hears misdemeanor cases , traffic violations , and other petty criminal infractions . The justice of the peace may also
have authority over cases involving small debts , landlord and tenant disputes , or other small claims court proceedings . Proceedings before justices of the
peace are often faster and less formal than the proceedings in other courts . In some jurisdictions a party convicted or found liable before a justice of the
peace may have the right to a trial de novo before the judge of a higher court rather than an appeal strictly considered . A justice of the peace also performs
civil marriages . Arizona ( edit ) A justice of the peace has the same jurisdiction as a municipal magistrate with respect to traffic and misdemeanor cases and
restraining orders , though over cases whose affairs are not contained within the confines of a single municipality .
</item 20>
=== END ITEM id=9112fe71ae8d7872 ===
