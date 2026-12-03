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

=== ITEM id=aed681df1f562b54 ===
Gold sentences and facts:
Sentence 0: A Beautiful Mind is the original soundtrack album, on the Decca Records label, of the 2001 film "A Beautiful Mind" starring Russell Crowe, Jennifer Connelly (who won the Academy Award for Best Supporting Actress for her role as "Alicia Nash"), Christopher Plummer and Paul Bettany. The original score and songs were composed and conducted by James Horner.
  Fact 0.0: A Beautiful Mind is the original soundtrack album on the Decca Records label.
  Fact 0.1: A Beautiful Mind is the soundtrack album of the 2001 film 'A Beautiful Mind'.
  Fact 0.2: The 2001 film A Beautiful Mind starred Russell Crowe, Jennifer Connelly, Christopher Plummer, and Paul Bettany.
  Fact 0.3: Jennifer Connelly won the Academy Award for Best Supporting Actress for her role as 'Alicia Nash'.
  Fact 0.4: The original score and songs of A Beautiful Mind were composed by James Horner.
  Fact 0.5: The original score and songs of A Beautiful Mind were conducted by James Horner.
Sentence 1: Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe, specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015) and Captain America: Civil War (2016), for which he garnered praise. He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
  Fact 1.0: Paul Bettany was born on 27 May 1971.
  Fact 1.1: Paul Bettany is an English actor.
  Fact 1.2: Paul Bettany is known for his voice role as J.A.R.V.I.S. in the Marvel Cinematic Universe.
  Fact 1.3: Paul Bettany is known for his voice role as the Vision in the Marvel Cinematic Universe.
  Fact 1.4: Paul Bettany's Marvel films include Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil War (2016).
  Fact 1.5: Paul Bettany garnered praise for Captain America: Civil War.
  Fact 1.6: Paul Bettany first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000).
  Fact 1.7: Paul Bettany appeared in director Brian Helgeland's film A Knight's Tale (2001).
  Fact 1.8: Paul Bettany has gone on to appear in a wide variety of films.
  Fact 1.9: Paul Bettany appeared in A Beautiful Mind (2001), Master and Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).

Retrieved items:
<item 1>
Figwit
Bret McKenzie, half of the musical comedy duo Flight of the Conchords and a Wellington native, first landed a small role as an extra in The Lord of the Rings:
The Fellowship of the Ring. He appears sitting next to Aragorn during the council in Rivendell scene. When it is decided that the Ring must be destroyed, Frodo
offers to take the Ring to Mordor, and Elrond proclaims the formation of the Fellowship of the Ring. The elf was dubbed ``Figwit ''by Tolkien fan Iris Hadad;
after seeing Frodo agree to take the ring, saying`` I will take it'', the film switches to a shot where Figwit can be seen standing on the far right, and
Hadad's initial reaction was ``Frodo is grea... who is THAT?!? ''Later, Hadad corresponded with her university friend Sherry de Andres, and the two created the
first Figwit fan website, www.figwitlives.net, calling him`` Legolas for the thinking woman''.
</item 1>

<item 2>
Hugo Weaving
Hugo Wallace Weaving (born 4 April 1960) is a British - Australian film and stage actor. He is best known for playing Agent Smith in The Matrix trilogy (1999 --
2003), Elrond in The Lord of the Rings (2001 -- 2003) and The Hobbit (2012 -- 2014) film trilogies, V in V for Vendetta (2006), Red Skull in Captain America:
The First Avenger (2011) and Tom Doss in Hacksaw Ridge (2016).
</item 2>

<item 3>
Ian Holm
Holm raised his profile in 1997 with two prominent roles, as the stressed but gentle priest Vito Cornelius in The Fifth Element and the tormented plaintiff's
lawyer in The Sweet Hereafter. In 2001 he starred in From Hell as the physician Sir William Withey Gull. The same year he appeared as Bilbo Baggins in the
blockbuster film The Lord of the Rings: The Fellowship of the Ring, having previously played Bilbo's nephew Frodo Baggins in a 1981 BBC Radio adaptation of The
Lord of the Rings. He reappeared in the trilogy in The Lord of the Rings: The Return of the King (2003), for which he shared a SAG award for Outstanding
Performance by a Cast in a Motion Picture. He reprised his role as the elder Bilbo Baggins in the movie The Hobbit: An Unexpected Journey and The Hobbit: The
Battle of the Five Armies.
</item 3>

<item 4>
Black Widow (Natasha Romanova)
Feige indicated interest in doing a solo Black Widow film in September 2010 and in February 2014, development work had begun on it, with Jac Schaeffer hired in
January 2018 to write the script. That July, Cate Shortland was hired to direct. Previously, director Neil Marshall had expressed interest in directing the
film. Black Widow appears in the 2013 direct - to - video anime film Iron Man: Rise of Technovore, voiced by Clare Grant. Black Widow teams up with The Punisher
in the anime film Avengers Confidential: Black Widow & Punisher, voiced by Jennifer Carpenter.
</item 4>

<item 5>
Richard Armitage (actor)
Richard Crispin Armitage (born 22 August 1971) is an English film, television, theatre and voice actor. He received notice in the UK with his first leading role
as John Thornton in the British television programme North & South (2004). But it was his role as dwarf prince and leader Thorin Oakenshield in Peter Jackson's
film trilogy adaptation of The Hobbit that first brought him international recognition. Other notable roles include John Proctor in Yaël Farber's stage
production of Arthur Miller's The Crucible, Francis Dolarhyde in the American TV series Hannibal, Lucas North in the British TV drama Spooks, John Porter in the
British TV drama Strike Back, and Guy of Gisborne in the British TV drama Robin Hood. He more recently voiced Trevor Belmont in the Netflix adaptation of
Castlevania.
</item 5>

<item 6>
Emma Peel
Emma Peel is a fictional spy played by Diana Rigg in the British 1960s adventure television series The Avengers, and by Uma Thurman in the 1998 film version.
She was born Emma Knight, the daughter of an industrialist, Sir John Knight.
</item 6>

<item 7>
Ant-Man (film)
Hayley Lovitt makes a nonspeaking cameo as Janet van Dyne / Wasp. Tom Kenny provides the voice of a toy rabbit that Scott gives to Cassie.
</item 7>

<item 8>
Andy Serkis
In 2015, Serkis began playing Ulysses Klaue in the Marvel Cinematic Universe, beginning with Avengers: Age of Ultron, which will be followed by Black Panther
(2018). Serkis has his own production company and motion capture workshop, The Imaginarium Studios in London, which he used for Jungle Book. He made his
directorial debut with Imaginarium's 2017 film Breathe.
</item 8>

<item 9>
Boyd Kirkland
Boyd Douglas Kirkland (November 4, 1950 – January 27, 2011) was an American television director of animated cartoons. He was best known for his work on "X-Men
Evolution". His other famous works included "". He suffered from idiopathic pulmonary fibrosis (IPF) and interstitial lung disease (ILD). While in ICU at Ronald
Reagan UCLA Medical Center, he died waiting for a lung transplant on January 27, 2011. He has a book dedicated to him called Guardians of the Galaxy cosmic
team-up.
</item 9>

<item 10>
Marvel Comics
Marvel counts among its characters such well-known superheroes as Spider-Man, Iron Man, Captain America, Wolverine, Thor, Hulk, Ant-Man, such teams as the
Avengers, the Guardians of the Galaxy, the Fantastic Four, the Inhumans and the X-Men, and antagonists such as Doctor Doom, The Enchantress, Green Goblin,
Ultron, Doctor Octopus, Thanos, Magneto and Loki. Most of Marvel's fictional characters operate in a single reality known as the Marvel Universe, with locations
that mirror real-life cities. Characters such as Spider-Man, the Fantastic Four, the Avengers, Daredevil and Doctor Strange are based in New York City, whereas
the X-Men have historically been based in Salem Center, New York and Hulk's stories often have been set in the American Southwest.
</item 10>

<item 11>
Joey Johnson (Days of Our Lives)
Joey Johnson is a fictional character from Days of Our Lives, an American soap opera on the NBC network, currently portrayed by James Lastovic. Introduced in
2008, Joey was created by head writers Dena Higley and Victor Gialanella as the youngest child of supercouple, Steve ``Patch ''Johnson and Kayla Brady (Stephen
Nichols and Mary Beth Evans). The role was originated by siblings Brody and Jonas -- who vacated the role in 2009 when the character was written out. Child
actor, Jadon Wells appeared in the role of Joey on a recurring basis from 2012 to 2014. In 2015, the character was rapidly aged to 16 when Lastovic stepped into
the role. Joey returns having skipped out on boarding school suffering from abandonment issues. It is later revealed that Joey has secretly been conspiring with
Ava Vitali (Tamara Braun) to orchestrate Patch and Kayla's reunion. Unbeknownst to Joey, Ava is his father's ex-lover and has caused quite a bit of trouble for
Kayla and the rest of the Brady family.
</item 11>

<item 12>
Magnus Fiennes
Magnus Fiennes was born in Suffolk, England in 1965, a son of photographer Mark Fiennes and novelist Jennifer Lash. He married Maya Docik in 1995, and they have
two daughters. One of six siblings, he is brother to actors Ralph Fiennes and Joseph Fiennes, and film makers Sophie Fiennes and Martha Fiennes. Another
brother, Jacob, is a conservationist. His foster brother, Michael Emery, is an archaeologist.
</item 12>

<item 13>
Sean Hampton
Born in Ocala, Florida, Hampton is the youngest of five children of a dentist father and a professional model mother. After graduating high school, Hampton
enrolled at Stetson University to pursue a career in law. While in school he not only joined Sigma Nu fraternity (Delta Mu chapter), but caught onto acting.
After college he married his current wife Jennifer and the two moved to Los Angeles where they currently reside.
</item 13>

<item 14>
The Spy Who Dumped Me
The Spy Who Dumped Me Theatrical release poster Directed by Susanna Fogel Produced by Brian Grazer Erica Huggins Written by Susanna Fogel David Iserson Starring
Mila Kunis Kate McKinnon Justin Theroux Sam Heughan Gillian Anderson Music by Tyler Bates Cinematography Barry Peterson Edited by Johnathan Schwartz Production
company Imagine Entertainment Lionsgate Bron Studios Distributed by Lionsgate Release date August 3, 2018 (2018 - 08 - 03) (United States) Running time 117
minutes Country United States Language English Budget $40 million Box office $72 million
</item 14>

<item 15>
Mikael Persbrandt
Mikael Åke Persbrandt (born 25 September 1963) is a Swedish actor. In Swedish films he is perhaps best known for playing Gunvald Larsson in the Beck series of
movies. He is internationally known for his starring role in the Academy Award winning feature, In a Better World, directed by Susanne Bier. His performance
earned him a 2011 European Film Award nomination for Best Actor. Other parts include the role of Carl Hamilton from the novels by Jan Guillou, as well as Beorn
in The Hobbit.
</item 15>

<item 16>
Snow White and the Huntsman
Kristen Stewart as Snow White Raffey Cassidy as young Snow White Chris Hemsworth as Eric the Huntsman Charlize Theron as Queen Ravenna, Snow White's evil
stepmother Izzy Meikle - Small as young Ravenna Sam Claflin as William, son of Duke Hammond Xavier Atkins as young William Sam Spruell as Finn, Ravenna's
brother and enforcer Elliot Reeve as young Finn Vincent Regan as Duke Hammond, William's father Lily Cole as Greta, a young girl who befriends Snow White Noah
Huntley as King Magnus, Snow White's father Liberty Ross as Queen Eleanor, Snow White's mother Chris Obi as the voice of Mirror Man, the physical form of the
Magic Mirror Rachael Stirling as Anna Hattie Gotobed as Lily Greg Hicks as Black Knight General Peter Ferdinando as Black Knight Anastasia Hille as Ravenna's
Mother
</item 16>

<item 17>
Linda Cardellini
Linda Edna Cardellini (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and Geeks, Samantha Taggart on ER, Velma
Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series Mad Men, Meg Rayburn on the Netflix
original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for voicing roles in animated projects
such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity Falls, and Megan in Sanjay and
Craig.
</item 17>

<item 18>
Everywoman's Husband
Everywoman's Husband is a 1918 American silent drama film directed by Gilbert P. Hamilton and starring Gloria Swanson. A print of the film is preserved at the
UCLA Film and Television Archive.
</item 18>

<item 19>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom in season 3, Girlfriends' Guide to Bossing Up in season 4, and Girlfriends' Guide to
Ever After in season 5) is an American comedy-drama television series developed by Marti Noxon for the American cable network Bravo. Based on the "Girlfriends'
Guides" book series by Vicki Iovine, the series revolves around Abby McCarthy, a self-help author who finds solace in new friends and adventures as she faces an
impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett and Necar Zadegan co-star. Janeane Garofalo was part of the main cast for the
first seven episodes of season 1 before departing the cast. She was replaced in episode 8 with Alanna Ubach. Paul Adelstein co-starred as a main cast member for
the first two seasons, before being reduced to a recurring character for the third and fifth seasons. Retta recurred during the show's second season before
being promoted to the main cast at the start of season 3.
</item 19>

<item 20>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardner, in the Netflix
Original Series Atypical.
</item 20>

<item 21>
Gustaf Skarsgård
Gustaf Skarsgård was born in Stockholm, Sweden, to Swedish actor Stellan Skarsgård and his first wife, My, a physician. He has five siblings: Alexander, Sam,
Bill, Eija and Valter, and two half-brothers Ossian and Kolbjörn from his father's second wife, Megan Everett. Alexander, Bill, and Valter are also actors. His
godfather is Swedish actor Peter Stormare.
</item 21>

<item 22>
San Andreas (film)
On May 28, Will Yun Lee joined the cast to play Dr. Kim Park, the co-director of the Caltech Seismology Lab in the film. On June 11, Australian singer and
actress Kylie Minogue joined the film to play Gruffudd's sister.
</item 22>

<item 23>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015) and Captain America: Civil War
(2016), for which he garnered praise. He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and
director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and
Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 23>

<item 24>
Karl Urban
Karl - Heinz Urban (born 7 June 1972) is a New Zealand actor. He has played Julius Caesar and Cupid in Xena: Warrior Princess and Hercules: The Legendary
Journeys, Éomer in the second and third installments of Peter Jackson's The Lord of the Rings trilogy, Munder in Ghost Ship, Kirill in The Bourne Supremacy,
Black Hat in Priest, John Grimm in Doom, William Cooper in Red, Gavin in Pete's Dragon, Vincent in The Loft, Vaako in the second and third installments of the
Riddick film series, Dr. Leonard ``Bones ''McCoy in Star Trek, Star Trek Into Darkness and Star Trek Beyond, and Judge Dredd in Dredd. He won acclaim for his
performances in New Zealand films The Price of Milk and Out of the Blue. He also played the main character John Kennex in the short - lived television series
Almost Human. He plays Skurge in the 2017 Marvel Studios film Thor: Ragnarok.
</item 24>

<item 25>
Invisible Child
Invisible Child is a 1999 American television drama film starring Rita Wilson as a mother who imagines she has three children when she has only two. Fearing his
wife may be institutionalized because of her delusional disorder, her husband goes along with this charade as though it is perfectly normal. The 10-year-old
daughter assists her father in facilitating the delusion. The youngest child seems to really believe that he has a sister named "Maggie." They hire a nanny who
initially goes along with the family's unusual situation, but she becomes concerned about the effects on the real children and reports the family to child
protective services.
</item 25>

<item 26>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is known for voicing the role of Lois Griffin on the
animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 26>

<item 27>
Julia Roberts
Her films have collectively brought box office receipts of over US $2.8 billion, making her one of the most successful actresses in terms of box office
receipts. Her most successful films include Mystic Pizza (1988), Steel Magnolias (1989), Pretty Woman (1990), Sleeping with the Enemy (1991), The Pelican Brief
(1993), My Best Friend's Wedding (1997), Notting Hill (1999), Runaway Bride (1999), Ocean's Eleven (2001), Ocean's Twelve (2004), Charlie Wilson's War (2007),
Valentine's Day (2010), Eat Pray Love (2010), Money Monster (2016), and Wonder (2017). Roberts was nominated for the Primetime Emmy Award for Outstanding
Supporting Actress in a Limited Series or Movie for her performance in the HBO television film The Normal Heart (2014).
</item 27>

<item 28>
Mara Wilson
Mara Elizabeth Wilson (born July 24, 1987) is an American writer and former child actress. She is known for playing Natalie Hillard in Mrs. Doubtfire (1993),
Susan Walker in Miracle on 34th Street (1994), Matilda Wormwood in Matilda (1996) and Lily Stone in Thomas and the Magic Railroad (2000). Since retiring from
film acting, Wilson has focused on writing.
</item 28>

<item 29>
Paul Allen
Allen and his sister Jody Allen together were the owners and executive producers of Vulcan Productions, a television and film production company headquartered
in Seattle within the entertainment division of Vulcan Inc. Their films have received various recognition, ranging from a Peabody to Independent Spirit Awards,
Grammys and Emmys. In 2014 alone, Allen's film, "We The Economy," won 12 awards including a Webby award for best Online News & Politics Series. The films have
also been nominated for Golden Globes and Academy Awards among many others. Vulcan Productions' films and documentary projects include "Far from Heaven" (2002),
"Hard Candy" (2005), "Rx for Survival: A Global Health Challenge" (2005), "Where God Left His Shoes" (2006), "" (2007), "This Emotional Life" (2010), "We The
Economy" (2014) "Racing Extinction" (2015) and Oscar-nominated "Body Team 12" (2015).
</item 29>

<item 30>
Stig Olin
He was the father of actress Lena Olin and singer Mats Olin. He was married to film actresses Britta Holmberg and Helena Kallenbäck.
</item 30>

<item 31>
Patrick Stewart
In the 1980s, Stewart began working in American television and film, with roles such as Captain Jean - Luc Picard in Star Trek: The Next Generation and its
successor films, as Professor Charles Xavier in the X-Men series of superhero movies, the lead of the Starz TV series Blunt Talk, and voice roles such as CIA
Deputy Director Avery Bullock in American Dad! and the poo emoji in The Emoji Movie. Having remained with the Royal Shakespeare Company, in 2008 Stewart played
King Claudius in Hamlet on the West End and won a second Olivier Award.
</item 31>

<item 32>
Taylor Armstrong
Taylor Armstrong Armstrong at the 2012 GQ Men of the Year Awards Shana Lynette Hughes (1971 - 06 - 10) June 10, 1971 (age 46) Independence, Kansas, United
States Residence Beverly Hills, California, United States Other names Shana Taylor, Shana Ford, Taylor Ford Occupation Television personality, philanthropist
Years active 2010 -- present Known for The Real Housewives of Beverly Hills Spouse (s) Russell Armstrong (2005 -- 2011; his death) John Bluher (2014 -- present)
Children
</item 32>

<item 33>
The Cleveland Show
Sanaa Lathan voices Donna Tubbs, the wife of Cleveland, stepmother of Cleveland Brown Jr., and mother of Roberta and Rallo Tubbs. In developing the character,
Lathan said that the producers ``wanted her to be educated, but to have some edge. ''Prior to voicing Donna, Lathan had only one other voice credit in a
relatively low - budget film entitled The Golden Blaze. In addition to the show, she also primarily worked as an actress in such films as Alien vs. Predator,
Love & Basketball and The Family That Preys.
</item 33>

<item 34>
Black Widow (Natasha Romanova)
Scarlett Johansson portrayed the character in the films Iron Man 2 (2010), The Avengers (2012), Captain America: The Winter Soldier (2014), Avengers: Age of
Ultron (2015) and Captain America: Civil War (2016) as a part of the Marvel Cinematic Universe franchise.
</item 34>

<item 35>
Scarlett O'Hara
Scarlett O'Hara Scarlett O'Hara as portrayed by Vivien Leigh in the 1939 film adaptation of Gone with the Wind First appearance Gone with the Wind Created by
Margaret Mitchell Portrayed by Vivien Leigh (Gone with the Wind) Joanne Whalley (Scarlett) Information Full name Katie Scarlett O'Hara Gender Female Family
Gerald O'Hara (father, deceased) Ellen Robillard O'Hara (mother, deceased) Susan Elinor ``Suellen ''O'Hara Benteen (sister) Caroline Irene`` Carreen'' O'Hara
(sister) Gerald O'Hara Jr. (name of 3 brothers, all deceased) Spouse (s) Charles Hamilton (1st; deceased) Frank Kennedy (2nd; deceased) Rhett Butler (3rd)
Children Wade Hampton Hamilton (son with Charles) Ella Lorena Kennedy (daughter with Frank) Eugenie Victoria ``Bonnie Blue ''Butler (daughter with Rhett;
deceased) Katie Colum`` Cat'' Butler (daughter with Rhett in Scarlett) Relatives Langston Butler (father - in - law named in Scarlett;
</item 35>

<item 36>
Stephen Trombley
Stephen Trombley (Born Star Lake, New York, 8 December 1954) is an American author, filmmaker and musician. He took British citizenship in 2003 and is a dual
national. He is president of the independent film and television production company Worldview Pictures.
</item 36>

<item 37>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 37>

<item 38>
Avengers: Infinity War
In October 2014, Marvel announced a two - part sequel to Avengers: Age of Ultron, titled Avengers: Infinity War. Part 1 was scheduled to be released on May 4,
2018, with Part 2 scheduled for May 3, 2019. In April 2015, Marvel announced that Anthony and Joe Russo would direct both parts of Avengers: Infinity War, with
back - to - back filming expected to begin in 2016. The same month, Kevin Feige said that the Infinity War films would be two distinct films ``because they
(have) such shared elements, it felt appropriate... to (subtitle the films) like that. But I would n't call it one story that's cut in half. I would say it's
going to be two distinct movies. ''By May 2015, Christopher Markus and Stephen McFeely had signed on to write the screenplays for both parts of the film, which
draws inspiration from Jim Starlin's 1991`` The Infinity Gauntlet'' comic and Jonathan Hickman's 2013 ``Infinity ''comic.
</item 38>

<item 39>
Eye of Agamotto
The Eye of Agamotto appeared in Doctor Strange (2016). The Eye has the ability to manipulate probabilities and time, as it contains the Time Stone, which is one
of the Infinity Stones. The Eye reappears in Strange's possession during Thor: Ragnarok (2017) when Thor seeks the whereabouts of his father. The Eye once again
appears in Avengers: Infinity War (2018), in which it is targeted by Thanos, who is collecting the Infinity Stones. After arriving and fighting against Thanos
on Titan, Thanos manages to snatch and crush the eye, revealing it as a fake as the Time Stone is not present in it. Strange ultimately surrenders the Time
Stone to Thanos in exchange for sparing Tony Stark's life.
</item 39>

<item 40>
Captain America: Civil War
In 1991, the brainwashed super-soldier James ``Bucky ''Barnes is dispatched from a Hydra base in Siberia to intercept an automobile carrying a case of
super-soldier serum. In the present day, approximately one year after Ultron's defeat in the nation of Sokovia at the hands of the Avengers, Steve Rogers,
Natasha Romanoff, Sam Wilson, and Wanda Maximoff stop Brock Rumlow from stealing a biological weapon from a lab in Lagos. Rumlow blows himself up, hoping to
kill Rogers. When Maximoff throws the explosion into the sky with telekinesis, it damages a nearby building, killing several Wakandan humanitarian workers.
</item 40>

<item 41>
Ant-Man (film)
Additionally, John Slattery and Hayley Atwell reprise their roles as Howard Stark and Peggy Carter, respectively, from previous MCU media. Slattery stated that
his involvement in Ant - Man was ``not that much more ''than his participation in Iron Man 2, while Atwell described her appearance as being`` more of a
cameo''. Abby Ryder Fortson portrays Cassie, the daughter of Lang and Maggie; Gregg Turkington appears as Dale, the manager of a Baskin - Robbins store; and
Martin Donovan plays Mitchell Carson, a former member of S.H.I.E.L.D. who works for Hydra and looks to purchase the Yellowjacket technology. YouTuber Anna Akana
portrays a writer in Luis' story at the end of the film. Garrett Morris, who portrayed Ant - Man in a Saturday Night Live sketch, appears as a taxi driver. Ant
- Man co-creator Stan Lee makes a cameo appearance in the film as a bartender. Chris Evans and Sebastian Stan make uncredited appearances during the
post-credits scene as Steve Rogers / Captain America and Bucky Barnes / Winter Soldier, respectively.
</item 41>

<item 42>
Grown Ups (film)
His wife Deanne (Maya Rudolph), the primary breadwinner of the family, is pregnant with another child and shares the house with her mother (Ebony Jo - Ann). Rob
(Rob Schneider), nicknamed Carrot, has been divorced three times and holds custody of his daughters Jasmine, Amber, and Bridget (Madison Riley, Jamie Chung, and
Ashley Loren). His current wife, Gloria (Joyce Van Patten), is 30 years older than him. Marcus (David Spade) is a slacker and lothario. All five friends
regularly harass each other in comedic fashion throughout the film: Lenny for being rich, Eric for being overweight, Kurt for being skinny and useless, Rob for
his continuous use of the joke`` Maize!'' and for having a much older wife, and Marcus for being sexually juvenile.
</item 42>

<item 43>
David Lee (still photographer)
He is the younger brother of film director Spike Lee, and has done the still photography for all of his older brother's feature films with the exception of "Get
on the Bus" and "He Got Game". Other films he has done still photography for include "The Preacher's Wife", "The Best Man", "Pollock", "Made", "Eternal Sunshine
of the Spotless Mind", "American Gangster" and the television series "The Wire".
</item 43>

<item 44>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 44>

<item 45>
Anna (Frozen)
Princess Anna of Arendelle is a fictional character who appears in Walt Disney Animation Studios' 53rd animated film Frozen. She is voiced by Kristen Bell as an
adult. At the beginning of the film, Livvy Stubenrauch and Katie Lopez provided her speaking and singing voice as a young child, respectively. Agatha Lee Monn
portrayed her as a nine - year - old (singing).
</item 45>

<item 46>
Avengers: Age of Ultron
In the aftermath, the Hulk, unwilling to endanger Romanoff by being with her, departs in a Quinjet, while the Vision confronts and seemingly destroys Ultron's
last remaining body.
</item 46>

<item 47>
The Spy Who Dumped Me
The Spy Who Dumped Me is a 2018 American action comedy film directed by Susanna Fogel and co-written by Fogel and David Iserson. The film stars Mila Kunis, Kate
McKinnon, Justin Theroux, Sam Heughan, Hasan Minhaj and Gillian Anderson and follows two best friends who are chased through Europe by assassins after one of
their ex-boyfriends turns out to be a CIA agent. The film was released in the United States on August 3, 2018, by Lionsgate. It has grossed over $72 million and
received mixed reviews from critics, who questioned the film's intended genre and tone but praised the performances.
</item 47>

<item 48>
Black Widow (Natasha Romanova)
Scarlett Johansson portrayed the character in the films Iron Man 2 (2010), The Avengers (2012), Captain America: The Winter Soldier (2014), Avengers: Age of
Ultron (2015), Captain America: Civil War (2016), Avengers: Infinity War (2018) and the Untitled Avengers film (2019) as a part of the Marvel Cinematic Universe
franchise.
</item 48>

<item 49>
Colleen Ballinger
Ballinger then purchased a new home in Encino, California. Ballinger met actor Erik Stocklin in 2016 when she cast him to play Miranda's love interest in Haters
Back Off. The couple began dating by early 2018 and confirmed the relationship publicly in June 2018. Later the same month, Ballinger announced that she and
Stocklin are engaged and expecting their first child.
</item 49>

<item 50>
Ashley Wilkes
Ashley is the man with whom Scarlett O'Hara is obsessed. Gentlemanly yet indecisive, he loves Scarlett, but finds he has more in common with Melanie, his
distant cousin and later his wife. However, he is tormented by his attraction to Scarlett. Unfortunately for him and Scarlett, his failure to deal with his true
feelings for her ruins any chance she has for real happiness with Rhett Butler. Ashley is a complicated character. He is not sympathetic to the cause of the
North. However, he is n't an ardent Confederate patriot, either. What Ashley loves about the South is the serene, peaceful life that he and his dear ones know
at Twelve Oaks and similar plantations. At one point (following the war) he comments to Scarlett that ``had the war not come he would have spent his life
happily buried at Twelve Oaks. ''
</item 50>

<item 51>
Thanos
The character appears in various Marvel Cinematic Universe films, including The Avengers (2012), portrayed by Damion Poitier, and Guardians of the Galaxy
(2014), Avengers: Age of Ultron (2015), Avengers: Infinity War (2018), and its untitled sequel (2019), portrayed by Josh Brolin through voice and motion
capture. The character has appeared in various comic adaptations, including animated television series, arcade, and video games.
</item 51>

<item 52>
List of Ghost Whisperer characters
Jim Clancy, played by David Conrad is Melinda's (Jennifer Love Hewitt) husband. He is the only cast member other than Hewitt to appear in every episode.
</item 52>

<item 53>
Adewale Akinnuoye-Agbaje
Adewale Akinnuoye - Agbaje (/ ˌædeɪˈwɑːleɪ ˌækɪˈnuː. eɪ ɑː ɡˈbɑːdʒeɪ /; born 22 August 1967) is an English actor and former fashion model. He is best known for
his roles as Lock - Nah in The Mummy Returns, Nykwana Wombosi in The Bourne Identity, Mr. Eko on Lost, and Simon Adebisi on Oz. His more recent roles include
Malko in the fifth season of the HBO series Game of Thrones, providing the voice to the title character on the animated series Major Lazer, Dave Duerson in the
NFL biopic drama Concussion, and Killer Croc in Suicide Squad.
</item 53>

<item 54>
List of Marvel Cinematic Universe films
Film U.S. release date Director (s) Screenwriter (s) Producer Iron Man 3 May 3, 2013 (2013 - 05 - 03) Shane Black Drew Pearce and Shane Black Kevin Feige Thor:
The Dark World November 8, 2013 (2013 - 11 - 08) Alan Taylor Christopher Yost and Christopher Markus & Stephen McFeely Captain America: The Winter Soldier April
4, 2014 (2014 - 04 - 04) Anthony and Joe Russo Christopher Markus & Stephen McFeely Guardians of the Galaxy August 1, 2014 (2014 - 08 - 01) James Gunn James
Gunn and Nicole Perlman Avengers: Age of Ultron May 1, 2015 (2015 - 05 - 01) Joss Whedon Ant - Man July 17, 2015 Peyton Reed Edgar Wright & Joe Cornish and Adam
McKay & Paul Rudd
</item 54>

<item 55>
Camilla Luddington
Luddington has worked mainly in the United States. In February 2011, the Daily Mail described her as ``on the path to fame and fortune after being cast as
Catherine Middleton in William & Kate: The Movie, a TV movie about the relationship between Prince William and Catherine`` Kate ''Middleton. Luddington joined
the cast of the Showtime comedy - drama series Californication for its fifth season, playing a nanny. She also joined the cast of season five of the HBO vampire
drama True Blood, as Claudette Crane, a faerie. In July 2012, Luddington joined the cast of Grey's Anatomy as Dr. Jo Wilson in a recurring role. In June 2013 it
was announced that she would be a series regular from season ten onward. In October 2012, Camilla appeared on a Halloween special of E!'s popular fashion
programme, Fashion Police, alongside a panel of Joan Rivers, Kelly Osbourne, George Kotsiopoulos and Kris Jenner.
</item 55>

<item 56>
Amy McKenzie
Amy McKenzie (born August 2, 1959 in Appleton, Wisconsin) is an American producer, director, and actress. She is one of the founders of the New Age Vaudeville
theatre company and the Third Avenue Playhouse.
</item 56>

<item 57>
Guardians of the Galaxy (film)
Perlman began working on the screenplay in 2009. Producer Kevin Feige first publicly mentioned Guardians of the Galaxy as a potential film in 2010 and Marvel
Studios announced it was in active development at the San Diego Comic - Con International in July 2012. Gunn was hired to write and direct the film that
September. In February 2013, Pratt was hired to play Peter Quill / Star - Lord, and the supporting cast members were subsequently confirmed. Principal
photography began in July 2013 at Shepperton Studios in England, with filming continuing in London before wrapping up in October 2013. Post-production was
finished on July 7, 2014.
</item 57>

<item 58>
Tara Knowles
Tara Grace Knowles - Teller First appearance ``Pilot ''(2008) Last appearance`` A Mother's Work'' (2014) Created by Kurt Sutter Portrayed by Maggie Siff
Information Nickname (s) Doc Gender Female Occupation Attending Surgeon at St. Thomas Hospital Pediatric Surgery Neonatal Surgery Trauma Surgery Title M.D.
F.A.C.S. Spouse (s) Jax Teller Children Abel Teller Thomas Teller
</item 58>

<item 59>
Avengers: Infinity War
Anthony Russo added the film was inspired by 1990s heist films, with Thanos`` on a smash - and - grab (to acquire the Infinity Stones), and everybody's trying
to catch up the whole movie''. In May 2016, the Russos revealed that they would retitle the two films, to further remove the misconception that they were one
large film split in two, with Joe stating, ``The intention is we will change (the titles), we just have n't come up with (them) yet. ''That July, Marvel
revealed the film's title would be shortened to simply Avengers: Infinity War.
</item 59>

<item 60>
Scarlett O'Hara
Rhett Butler, a wealthy older bachelor and a society pariah, overhears Scarlett express her love to Ashley during a barbecue at Twelve Oaks, the Wilkes' estate.
Rhett admires Scarlett's willfulness and her departure from accepted propriety as well as her beauty. He pursues Scarlett, but is aware of her impetuousness,
childish spite, and her fixation on Ashley. He assists Scarlett in defiance of proper Victorian mourning customs when her husband, Charles Hamilton, dies in a
training camp, and Rhett encourages her hoydenish behavior (by antebellum custom) in Atlanta society. Scarlett, privately chafing from the strict rules of
polite society, finds friendship with Rhett liberating.
</item 60>

<item 61>
Ralph Breaks the Internet
Jane Lynch as Sergeant Tamora Jean Calhoun, the lead character of Hero's Duty and Fix - It Felix Jr.'s wife.
</item 61>

<item 62>
San Andreas (film)
On October 14, 2013, Dwayne Johnson closed a deal to star in the film, playing the role of a helicopter pilot searching for his daughter after an earthquake. On
February 4, 2014, Alexandra Daddario joined the cast. On March 12, 2014, Carla Gugino joined the cast, reuniting with Dwayne Johnson, with whom she starred in
Race to Witch Mountain and Faster. On March 14, 2014, Game of Thrones actor Art Parkinson joined the film's cast. On April 1, 2014, Archie Panjabi joined the
earthquake film. On April 5, 2014, Todd Williams also joined the film, to play Marcus Crowlings, an old Army friend of Johnson's character. On April 15, 2014,
Colton Haynes was added to the cast of the film. On April 29, Ioan Gruffudd joined the cast of the film. Gruffudd played Daniel Reddick, a wealthy real estate
developer who is dating Johnson's character's estranged wife. On May 28, Will Yun Lee joined the cast to play Dr.
</item 62>

<item 63>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 63>

<item 64>
Jacqueline MacInnes Wood
Jacqueline MacInnes Wood (born 17 April 1987) is a Canadian actress, disc jockey, singer and television host. She is best known for portraying Olivia Castle in
Final Destination 5 and Steffy Forrester in The Bold and the Beautiful, the latter earning her two Daytime Emmy Award nominations in 2012 and 2013.
</item 64>

<item 65>
Iron Man (2008 film)
Iron Man is a 2008 American superhero film based on the Marvel Comics character of the same name, produced by Marvel Studios and distributed by Paramount
Pictures. It is the first film in the Marvel Cinematic Universe (MCU). The film was directed by Jon Favreau, with a screenplay by the writing teams of Mark
Fergus and Hawk Ostby and Art Marcum and Matt Holloway. It stars Robert Downey Jr. as Tony Stark / Iron Man, alongside Terrence Howard, Jeff Bridges, Shaun
Toub, and Gwyneth Paltrow. In Iron Man, Tony Stark, an industrialist and master engineer, builds a powered exoskeleton and becomes the technologically advanced
superhero Iron Man.
</item 65>

<item 66>
Captain America: The Winter Soldier
Principal photography began on April 1, 2013, at the Raleigh Manhattan Beach Studios in Los Angeles, under the working title Freezer Burn. Scenes taking place
on the Lemurian Star were filmed on the Sea Launch Commander, docked in Long Beach, California. In early May, Dominic Cooper confirmed he would return as Howard
Stark. On May 14, 2013, production moved to Washington, D.C. with filming taking place at the National Mall and the Theodore Roosevelt Bridge. The following
day, Garry Shandling was spotted on set reprising his Iron Man 2 role of Senator Stern. Other filming locations in Washington, D.C. included the Willard Hotel
and Dupont Circle.
</item 66>

<item 67>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardener, in the Netflix
Original Series Atypical.
</item 67>

<item 68>
Deepwater Horizon (film)
On August 19, 2014, casting began, with actor Mark Wahlberg added in the lead role of the film. Wahlberg plays Mike Williams, a real - life electronics
technician on the Deepwater Horizon oil rig. On March 18, 2015, Gina Rodriguez was set to play a woman named Andrea Fleytas, who was on the bridge on board the
Deepwater Horizon at the time of the blowout, and frantically tried to contact the Coast Guard. On April 10, 2015, Deadline reported that Dylan O'Brien was in
talks to play Caleb Holloway. Kurt Russell joined the film on the same day O'Brien was in talks. Soon after, John Malkovich was confirmed cast, as a BP
representative who fatally underestimates the dangers of working on the rig. Kate Hudson was announced as a cast member in May, 2015, and playing the wife of
Wahlberg's character; her role will be her first on - screen pairing with Russell, her stepfather, although they shared no dialogue in the film.
</item 68>

<item 69>
List of Family Guy cast members
Mila Kunis voices Meg Griffin. Kunis won the role after auditions and a slight rewrite of the character, in part due to her performance on That '70s Show.
MacFarlane called Kunis back after her first audition, instructing her to speak slower, and then told her to come back another time and enunciate more. Once she
claimed that she had it under control, MacFarlane hired her. Kunis described her character as ``the scapegoat ''. She further explained,`` Meg gets picked on a
lot. But it's funny. It's like the middle child. She is constantly in the state of being an awkward 14 - year - old, when you're kind of going through puberty
and what - not. She's just in a perpetual mode of humiliation. And it's fun.''
</item 69>

<item 70>
Samuel L. Jackson
With Jackson's permission, his likeness was used for the Ultimate version of the Marvel Comics character Nick Fury. He has also played Fury in the Marvel
Cinematic Universe (MCU) films Iron Man (2008), Iron Man 2 (2010), Thor (2011), Captain America: The First Avenger (2011), The Avengers (2012), Captain America:
The Winter Soldier (2014), and Avengers: Age of Ultron (2015) as well as the TV show Marvel's Agents of S.H.I.E.L.D..
</item 70>

<item 71>
Karen Page
Karen's father, Dr. Paxton Page, fakes his own kidnapping and death so that he can assume the guise of the villain Death's - Head. Karen returns to her parents'
home in Fagan Corners, Vermont to investigate her father's disappearance. Daredevil follows her. In the ensuing battle between Daredevil and Death's Head,
Death's Head spills a vat of molten cobalt over Daredevil, but realizes that Karen is endangered. This brings him back to his senses, and he pushes Daredevil
and Karen to safety. He appears to die in this act of self - sacrifice, when he is coated in the molten cobalt. After the battle with Death's Head, Daredevil
reveals his true identity to Karen. She constantly fears for Matt's safety, but he can not give up fighting crime. Karen eventually leaves him and moves to
California to pursue an acting career. She finds work as an actress in a daytime soap opera.
</item 71>

<item 72>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom starting with season 3) is an American comedy - drama television series developed by
Marti Noxon for the American cable network Bravo. Based on the Girlfriends' Guides book series by Vicki Iovine, the series revolves around Abby McCarthy, a self
- help author who finds solace in new friends and adventures as she faces an impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett,
Necar Zadegan and Paul Adelstein co-star. Janeane Garofalo was part of the main cast for the first seven episodes of season 1 before departing the cast. She was
replaced in episode 8 with Alanna Ubach. Retta recurred during the show's second season before being promoted to the main cast at the start of season 3.
</item 72>

<item 73>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 73>

<item 74>
Cleveland Brown
In the earlier seasons of Family Guy, Cleveland frequently appeared alongside his wife Loretta Brown (voiced by Alex Borstein), until their divorce was
portrayed in the Family Guy season 4 episode ``The Cleveland -- Loretta Quagmire ''. The pilot episode of The Cleveland Show depicts Cleveland's farewell to the
familiar characters and settings of Family Guy. The Cleveland Show establishes its setting of Stoolbend, Virginia as Cleveland's childhood home town, and
introduces a new family and set of characters supporting Cleveland as lead. Following The Cleveland Show's cancellation in 2013, Cleveland returned to Family
Guy.
</item 74>

<item 75>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 75>

<item 76>
Dagmar Dolby
Dagmar Dolby is the widow of the surround sound pioneer Ray Dolby, who died in 2013. According to "Forbes", she has a net worth of $4.1 billion in January 2018.
</item 76>

<item 77>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 77>

<item 78>
List of How I Met Your Mother characters
Played by Wayne Brady, James is Barney's gay African - American half - brother; they are very alike and act as each other's ``wingmen ''. This changes when
James meets Tom, his future husband. Barney tries to stop his brother from marrying but changes his mind when he learns that they are adopting a baby. James
marries Tom and they have a son named Eli. In the season 6 episode`` Cleaning House,'' James finds out his father is Sam Gibbs after he and Barney discover an
unsent letter that their mother Loretta addressed to him. At the end of ``The Rebound Girl '', it is revealed that James and Tom have adopted an infant daughter
named Sadie. In`` Coming Back'', James announces that he is getting a divorce after Tom discovered him cheating. Robin wins James' wedding ring in ``The Poker
Game ''and refuses to give it back because James has been saying that she and Barney should not get married. Barney initially stands by his brother, but then
realizes that James' selfishness is what caused his own marriage to fail.
</item 78>

<item 79>
Aidan Turner
Aidan Turner (born 19 June 1983) is an Irish actor. He is best known for his roles as Kíli in the three - part fantasy film The Hobbit and Ross Poldark in the
2015 BBC adaptation of The Poldark Novels by Winston Graham. Notable television roles include those of Dante Gabriel Rossetti in Desperate Romantics, Ruairí
McGowan in The Clinic, and John Mitchell in the supernatural drama series Being Human.
</item 79>

<item 80>
Gwen Stacy
The character has been portrayed by Bryce Dallas Howard in the 2007 film Spider - Man 3 and by Emma Stone in the 2012 reboot film The Amazing Spider - Man and
its sequel The Amazing Spider - Man 2. In the upcoming 2018 film Spider - Man: Into the Spider - Verse, the character will be voiced by Hailee Steinfeld.
</item 80>

<item 81>
Mike and Dave Need Wedding Dates
Principal photography began on May 25, 2015, and lasted through August 13, 2015. On June 2, the main cast began filming in Oahu, Hawaii. On June 3, Efron was
spotted filming. On June 11, Kendrick was spotted filming. On June 12, Efron and DeVine were filming on a Hawaiian beach. On June 15, Efron was on set with
DeVine. On June 16, more filming occurred involving the film's main characters.
</item 81>

<item 82>
Freddie Stroma
Frederic Wilhelm C.J. Sjöström (born 8 January 1987), known professionally as Freddie Stroma, is a British actor and model, best known for playing Cormac
McLaggen in the Harry Potter film series and Luke in the 2011 musical comedy film A Cinderella Story: Once Upon a Song. He starred as Adam Cromwell on the
dramedy series Unreal, which premiered on Lifetime in June 2015. He starred as Brit Vayner in the 2016 Michael Bay war film, 13 Hours: The Secret Soldiers of
Benghazi. In 2016, he played H.G. Wells in the ABC series, Time After Time.
</item 82>

<item 83>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil
War (2016). He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's
film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the
World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 83>

<item 84>
Avengers: Age of Ultron
The Avengers fight amongst themselves when Stark secretly uploads J.A.R.V.I.S. -- who is still operational after hiding from Ultron inside the Internet -- into
the synthetic body. Thor returns to help activate the body, explaining that the gem on its brow -- one of the six Infinity Stones, the most powerful objects in
existence -- was part of his vision. This ``Vision ''and the Maximoffs accompany the Avengers to Sokovia, where Ultron has used the remaining vibranium to build
a machine to lift a large part of the capital city skyward, intending to crash it into the ground to cause global extinction. Banner rescues Romanoff, who
awakens the Hulk for the battle. The Avengers fight Ultron's army while Fury arrives in a Helicarrier with Maria Hill, James Rhodes and S.H.I.E.L.D. agents to
evacuate civilians. Pietro dies when he shields Barton from gunfire, and a vengeful Wanda abandons her post to destroy Ultron's primary body, which allows one
of his drones to activate the machine. The city plummets, but Stark and Thor overload the machine and shatter the landmass.
</item 84>

<item 85>
Iron Man
After issue # 99 (March 1968), the Tales of Suspense series was renamed Captain America. An Iron Man story appeared in the one - shot comic Iron Man and
Sub-Mariner (April 1968), before the ``Golden Avenger ''made his solo debut with The Invincible Iron Man # 1 (May 1968). The series' indicia gives its copyright
title Iron Man, while the trademarked cover logo of most issues is The Invincible Iron Man. Artist George Tuska began a decade long association with the
character with Iron Man # 5 (Sept. 1968). Writer Mike Friedrich and artist Jim Starlin's brief collaboration on the Iron Man series introduced Mentor, Starfox,
and Thanos in issue # 55 (Feb. 1973). Friedrich scripted a metafictional story in which Iron Man visited the San Diego Comic Convention and met several Marvel
Comics writers and artists. He then wrote the multi-issue`` War of the Super-Villains'' storyline which ran through 1975.
</item 85>

<item 86>
Linda Cardellini
Linda Edna Cardellini / kɑːrdɛlɪni / kar - DEL - i - NEE (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and
Geeks, Samantha Taggart on ER, Velma Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series
Mad Men, Meg Rayburn on the Netflix original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for
voicing roles in animated projects such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity
Falls, and Megan in Sanjay and Craig.
</item 86>

<item 87>
Zach McGowan
Zachary Brendan McGowan (born May 5, 1980) is an American film and television actor and voice - over artist. He is known for his roles in television series
Shameless as Jody, Agents of S.H.I.E.L.D. as Anton Ivanov / The Superior, Black Sails as Charles Vane, and The 100 as Roan. Other highlights include parts in
the films Terminator Salvation, The Hunt for Eagle One, and the sequel The Hunt for Eagle One: Crash Point. He guest - starred in the television series Numbers,
CSI: Miami, and Cold Case, with voice - over work for the Scream Awards, Animal Planet and the video games Tom Clancy's Ghost Recon: Future Soldier, Resident
Evil: Operation Raccoon City, and Iron Man.
</item 87>

<item 88>
Vivian Alamain
Vivian Alamain is a fictional character from the American NBC soap opera Days of Our Lives, played by Louise Sorel.
</item 88>

<item 89>
Aurora Teagarden
Bruce Dawson as John Queensland, an active member of the Real Murders Club who shares Aurora's passion to solve murders and later starts dating Aurora's mother
</item 89>

<item 90>
Black Widow (Natasha Romanova)
In 2004, Lionsgate Entertainment announced that a Black Widow motion picture, featuring the Natasha Romanova version, was in the script stage by screenwriter -
director David Hayter. Lionsgate subsequently dropped the project. The Ultimate version of Black Widow appears in the Ultimate Avengers animated direct - to -
video movie and its sequel, Ultimate Avengers 2, voiced by Olivia d'Abo. Scarlett Johansson portrays Natasha Romanoff / Black Widow in the Marvel Cinematic
Universe, beginning in 2010. Johansson made her debut appearance in Iron Man 2. She was cast after a scheduling conflict forced Emily Blunt to drop out of the
part. Johansson reprised the role in The Avengers (2012), Captain America: The Winter Soldier (2014), Avengers: Age of Ultron (2015), Captain America: Civil War
(2016), Avengers: Infinity War (2018) and will do so again for Infinity War's untitled 2019 sequel.
</item 90>

<item 91>
Little Miss Sunshine
Little Miss Sunshine is a 2006 American comedy-drama road film and the directorial debut of the husband-wife team of Jonathan Dayton and Valerie Faris. The
screenplay was written by first-time writer Michael Arndt. The film stars Greg Kinnear, Steve Carell, Toni Collette, Paul Dano, Abigail Breslin, and Alan Arkin,
and was produced by Big Beach Films on a budget of US$8 million. Filming began on June 6, 2005 and took place over 30 days in Arizona and Southern California.
</item 91>

<item 92>
Iron Man
After issue # 99 (March 1968), the Tales of Suspense series was renamed Captain America. An Iron Man story appeared in the one - shot comic Iron Man and
Sub-Mariner (April 1968), before the ``Golden Avenger ''made his solo debut with Iron Man # 1 (May 1968). The series' indicia gives its copyright title Iron
Man, while the trademarked cover logo of most issues is The Invincible Iron Man. Artist George Tuska began a decade long association with the character with
Iron Man # 5 (Sept. 1968). Writer Mike Friedrich and artist Jim Starlin's brief collaboration on the Iron Man series introduced Mentor, Starfox, and Thanos in
issue # 55 (Feb. 1973). Friedrich scripted a metafictional story in which Iron Man visited the San Diego Comic Convention and met several Marvel Comics writers
and artists. He then wrote the multi-issue`` War of the Super-Villains'' storyline which ran through 1975.
</item 92>

<item 93>
Manu Bennett
Jonathan Manu Bennett (born 10 October 1969) is a New Zealand - Australian actor. He is primarily known for portraying characters in epic fantasy works, such as
Crixus in the TV series Spartacus, Allanon in The Shannara Chronicles, Slade Wilson / Deathstroke in Arrow, and Azog the Defiler in the Hobbit film trilogy.
</item 93>

<item 94>
Iron Man 3
Iron Man 3 (stylized onscreen as Iron Man Three) is a 2013 American superhero film based on the Marvel Comics character Iron Man, produced by Marvel Studios and
distributed by Walt Disney Studios Motion Pictures. It is the sequel to 2008's Iron Man and 2010's Iron Man 2, and the seventh film in the Marvel Cinematic
Universe (MCU). The film was directed by Shane Black from a screenplay he co-wrote with Drew Pearce, and stars Robert Downey Jr. as Tony Stark / Iron Man,
alongside Gwyneth Paltrow, Don Cheadle, Guy Pearce, Rebecca Hall, Stephanie Szostak, James Badge Dale, Jon Favreau, and Ben Kingsley. In Iron Man 3, Tony Stark
deals with posttraumatic stress disorder caused by the events of The Avengers, while investigating a string of terrorist attacks led by the mysterious Mandarin,
and comes into a conflict with an old enemy: Aldrich Killian.
</item 94>

<item 95>
Keeping Up with the Joneses (film)
Jeff Gaffney (Zach Galifianakis) works as a Human Resources professional at a Defense contractor company called MBI, based in Atlanta. He and his wife Karen
(Isla Fisher) live in a nice cul - de-sac with their two children, who are away at summer camp. They make the acquaintance of their two new neighbors, Tim (Jon
Hamm) and Natalie Jones (Gal Gadot). Tim is a travel writer whose hobbies include glassblowing, and Natalie is a social media consultant, cooking blogger and
philanthropist. They are both impossibly good - looking, accomplished and stylish, yet overly friendly with the Gaffneys.
</item 95>

<item 96>
Linda Evans
Linda Evans (born Linda Evenstad on November 18, 1942), is an American actress known primarily for her roles on television. In the 1960s, she gained notice for
playing Audra Barkley, the daughter of Victoria Barkley (played by Barbara Stanwyck) in the Western television series, The Big Valley (1965 -- 1969). However,
she is most prominently known for the role of Krystle Carrington, the devoted wife of Blake Carrington (played by John Forsythe) in the 1980s ABC prime time
soap opera Dynasty, a role she played from 1981 to 1989.
</item 96>

<item 97>
Vivien Leigh
Vivien Leigh (born Vivian Mary Hartley, and also known as Lady Olivier after 1947; 5 November 1913 -- 8 July 1967) was an English stage and film actress. She
won two Academy Awards for Best Actress for her iconic performances as Scarlett O'Hara in Gone with the Wind (1939) and Blanche DuBois in the film version of A
Streetcar Named Desire (1951), a role she had also played on stage in London's West End in 1949. She also won a Tony Award for her work in the Broadway musical
version of Tovarich (1963).
</item 97>

<item 98>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 98>

<item 99>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is best known for voicing the role of Lois Griffin on
the animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 99>

<item 100>
Nightcrawler (comics)
After hinting for many years that Mystique was indeed Nightcrawler's biological mother, it was confirmed by writer Scott Lobdell in X-Men Unlimited # 4. In
2003, it was revealed that although Mystique was married to a wealthy German, Herr Wagner, Nightcrawler's father was Azazel, a member of a race of demonic -
looking mutants known as the Neyaphem which date back to Biblical times that were banished to another dimension by a race of angelic mutants. The storyline was
furthered by the revelation that fellow X-Man Archangel's healing blood did not heal Nightcrawler, and in fact caused him great pain.
</item 100>
=== END ITEM id=aed681df1f562b54 ===
