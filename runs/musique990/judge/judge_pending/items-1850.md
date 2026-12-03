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

=== ITEM id=6e0188dab0f99887 ===
Gold sentences and facts:
Sentence 0: "The Hobbit" is the tenth and final episode in the seventeenth season of the American animated television series "South Park". The 247th episode of the series overall, it premiered on Comedy Central in the United States on December 11, 2013. The story centers upon Wendy Testaburger's attempts to raise awareness of media impact on body image, which leads to a crusade by rapper Kanye West to convince the world that his fiancée, Kim Kardashian, is not a hobbit. The episode received largely positive reviews from critics, who praised Wendy's story arc and the return of West.
  Fact 0.0: 'The Hobbit' is the tenth and final episode in the seventeenth season of the American animated television series 'South Park'.
  Fact 0.1: 'The Hobbit' is the 247th episode of the series overall.
  Fact 0.2: 'The Hobbit' premiered on Comedy Central in the United States on December 11, 2013.
  Fact 0.3: The story of 'The Hobbit' centers upon Wendy Testaburger's attempts to raise awareness of media impact on body image.
  Fact 0.4: Wendy's attempts lead to a crusade by rapper Kanye West to convince the world that his fiancée, Kim Kardashian, is not a hobbit.
  Fact 0.5: The episode received largely positive reviews from critics.
  Fact 0.6: Critics praised Wendy's story arc in the episode.
  Fact 0.7: Critics praised the return of West in the episode.
Sentence 1: Trey Parker voices four of the main characters: Stan Marsh, Eric Cartman, Randy Marsh and Mr. Garrison. He also provides the voices of several recurring characters, such as Clyde Donovan, Mr. Hankey, Mr. Mackey, Stephen Stotch, Jimmy Valmer, Timmy Burch, Tuong Lu Kim and Phillip.
  Fact 1.0: Trey Parker voices four of the main characters: Stan Marsh, Eric Cartman, Randy Marsh, and Mr. Garrison.
  Fact 1.1: Trey Parker also provides the voices of several recurring characters, such as Clyde Donovan, Mr. Hankey, Mr. Mackey, Stephen Stotch, Jimmy Valmer, Timmy Burch, Tuong Lu Kim, and Phillip.
Sentence 2: Dian Bachar (; born October 26, 1970 in Denver, Colorado) is an American actor most notable for his roles in various films by or starring his friends Trey Parker and Matt Stone, such as "Cannibal! The Musical" (George Noon), "Orgazmo" (Ben Chapleski) and his most famous role as Kenny "Squeak" Scolari in 1998's "BASEketball", as well as making the occasional appearance on "South Park". He appeared as an alien engineer in "Galaxy Quest". Although the bulk of his scenes were cut, he can be seen on the DVD's "Special Features".
  Fact 2.0: Dian Bachar was born on October 26, 1970, in Denver, Colorado.
  Fact 2.1: Dian Bachar is an American actor.
  Fact 2.2: Dian Bachar is most notable for his roles in various films by or starring his friends Trey Parker and Matt Stone.
  Fact 2.3: Dian Bachar played George Noon in 'Cannibal! The Musical'.
  Fact 2.4: Dian Bachar played Ben Chapleski in 'Orgazmo'.
  Fact 2.5: Dian Bachar's most famous role was Kenny 'Squeak' Scolari in 1998's 'BASEketball'.
  Fact 2.6: Dian Bachar makes the occasional appearance on 'South Park'.
  Fact 2.7: Dian Bachar appeared as an alien engineer in 'Galaxy Quest'.
  Fact 2.8: Although the bulk of Dian Bachar's scenes were cut from 'Galaxy Quest', he can be seen on the DVD's 'Special Features'.

Retrieved items:
<item 1>
Aidan Turner
Aidan Turner (born 19 June 1983) is an Irish actor. He is best known for his roles as Kíli in the three - part fantasy film The Hobbit and Ross Poldark in the
2015 BBC adaptation of The Poldark Novels by Winston Graham. Notable television roles include those of Dante Gabriel Rossetti in Desperate Romantics, Ruairí
McGowan in The Clinic, and John Mitchell in the supernatural drama series Being Human.
</item 1>

<item 2>
Hugo Weaving
Hugo Wallace Weaving (born 4 April 1960) is a British - Australian film and stage actor. He is best known for playing Agent Smith in The Matrix trilogy (1999 --
2003), Elrond in The Lord of the Rings (2001 -- 2003) and The Hobbit (2012 -- 2014) film trilogies, V in V for Vendetta (2006), Red Skull in Captain America:
The First Avenger (2011) and Tom Doss in Hacksaw Ridge (2016).
</item 2>

<item 3>
Treebeard
In Peter Jackson's films The Lord of the Rings: The Two Towers (2002) and The Lord of the Rings: The Return of the King (2003), Treebeard is a combination of a
large animatronic model and a CGI construct; his voice is performed by John Rhys - Davies, who also portrays Gimli. In The Two Towers, Merry and Pippin run into
the Fangorn Forest in an attempt to escape a band of Uruk - hai and orcs that kidnapped them. There, they are pursued by one orc. Treebeard awakens, crushes the
orc, and takes Merry and Pippin to the ``White Wizard ''(later revealed to be a revived Gandalf) to see if they were`` little orcs'' or not. Assured that they
are not orcs, Treebeard keeps the hobbits with him for safety. The Ents at the Entmoot decline Merry and Pippin's request for help.
</item 3>

<item 4>
Elijah Wood
Elijah Jordan Wood (born January 28, 1981) is an American actor, voice actor, DJ, and producer. He is best known for his high - profile leading role as Frodo
Baggins in Peter Jackson's epic film trilogy The Lord of the Rings (2001 -- 03).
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
The Hobbit (South Park)
"The Hobbit" is the tenth and final episode in the seventeenth season of the American animated television series "South Park". The 247th episode of the series
overall, it premiered on Comedy Central in the United States on December 11, 2013. The story centers upon Wendy Testaburger's attempts to raise awareness of
media impact on body image, which leads to a crusade by rapper Kanye West to convince the world that his fiancée, Kim Kardashian, is not a hobbit. The episode
received largely positive reviews from critics, who praised Wendy's story arc and the return of West.
</item 6>

<item 7>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil
War (2016). He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's
film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the
World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 7>

<item 8>
List of American Dad! characters
Barry Robinson (voiced by Eddie Kaye Thomas for the normal voice, Craig Ferguson for the evil voice) -- Steve's morbidly obese friend, who has an inarticulate,
strident, and sloppy vocal quality. Stan disdains Barry, often impulsively yelling insults at him about his weight without even knowing why. Like Snot, Barry
can speak Klingon and seems to be able to read Quenya. Barry apparently has a fetish for Miss Piggy. His borderline mentally retarded and innocent personality
is the result of powerful anti-psychotic pills. In ``one episode ''after stopping his medication regimen, Barry turns into a deranged and demonic mastermind,
speaking in a low - pitched voice`` like Gary Oldman'', framing Steve for the destruction of Stan's beloved commemorative plates. Barry did this in an attempt
to replace Steve within his immediate family. Barry's madness grows worse over the episode, culminating with him trying to eliminate everyone that might get
between himself and Stan. Steve ultimately tricks Barry into taking his medication, reverting him back to his usual self.
</item 8>

<item 9>
The Lord of the Rings (film series)
Tolkien Starring Elijah Wood Ian McKellen Liv Tyler Viggo Mortensen Sean Astin Cate Blanchett John Rhys - Davies Bernard Hill Billy Boyd Dominic Monaghan
Orlando Bloom Christopher Lee Hugo Weaving Miranda Otto David Wenham Brad Dourif Karl Urban John Noble Sean Bean Ian Holm Andy Serkis (See below) Music by
Howard Shore Cinematography Andrew Lesnie Edited by John Gilbert (The Fellowship of the Ring) Michael J. Horton Jabez Olssen (The Two Towers) Jamie Selkirk (The
Return of the King) Production company WingNut Films The Saul Zaentz Company Distributed by New Line Cinema Release date 19 December 2001 (2001 - 12 - 19) (The
Fellowship of the Ring) 18 December 2002 (2002 - 12 - 18) (The Two Towers) 17 December 2003 (2003 - 12 - 17) (The Return of the King) Running time 558 minutes
(theatrical edition length) Country New Zealand United States Language English Budget $281,000,000 Box office $2,917,506,956
</item 9>

<item 10>
Andy Serkis
In 2015, Serkis began playing Ulysses Klaue in the Marvel Cinematic Universe, beginning with Avengers: Age of Ultron, which will be followed by Black Panther
(2018). Serkis has his own production company and motion capture workshop, The Imaginarium Studios in London, which he used for Jungle Book. He made his
directorial debut with Imaginarium's 2017 film Breathe.
</item 10>

<item 11>
Shrek
Mike Myers as Shrek Eddie Murphy as Donkey Cameron Diaz as Princess Fiona John Lithgow as Lord Farquaad Vincent Cassel as ``Monsieur ''Robin Hood Conrad Vernon
as Gingerbread Man Chris Miller as Geppetto / Magic Mirror Cody Cameron as Pinocchio / The Three Little Pigs Simon J. Smith as Three Blind Mice Christopher
Knights as Three Blind Mice and Thelonius Aron Warner as Big Bad Wolf Jim Cummings as Captain of the Guards Kathleen Freeman as Old Woman (Donkey's ex-owner)
Andrew Adamson as Duloc Mascot (a man dressed in a suit that looks like Lord Farquaad) Bobby Block as Baby Bear from the Three Bears Michael Galasso as Peter
Pan Elisa Gabrielli as additional voices
</item 11>

<item 12>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015) and Captain America: Civil War
(2016), for which he garnered praise. He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and
director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and
Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 12>

<item 13>
Gollum
Gollum is a fictional character from J. R. R. Tolkien's legendarium. He was introduced in the 1937 fantasy novel "The Hobbit", and became an important character
in its sequel, "The Lord of the Rings". Gollum was a Stoor Hobbit of the River-folk, who lived near the Gladden Fields. Originally known as Sméagol, he was
corrupted by the One Ring and later named Gollum after his habit of making "a horrible swallowing noise in his throat".
</item 13>

<item 14>
Sterling Holloway
Sterling Price Holloway Jr. (January 4, 1905 -- November 22, 1992) was an American character actor and voice actor who appeared in over 100 films and 40
television shows. He was also a voice actor for The Walt Disney Company, well known for his distinctive tenor voice, and served as the original voice of the
title character in Walt Disney's Winnie the Pooh.
</item 14>

<item 15>
John Bell (Scottish actor)
John Bell (born October 20, 1997) is a Scottish actor who played Bain in two installments of the Hobbit film series, Angus in Battleship, Helius in Wrath of the
Titans and as Toby Coleman in Tracy Beaker Returns.
</item 15>

<item 16>
Dog with a Blog
The Voice of ``Stan ''(Stephen Full) is the James - Jennings family's new dog who blogs and talks. He keeps his secret of talking from Ellen and Bennett, and
the only people who know that Stan can talk are Avery, Tyler, Chloe, Karl, and Grandma James. Stan hates noisy pomeranians and has a deep love of poodles. It is
shown that Avery is his favorite child which is also based on the fact they talk to each other the most of the three kids. As shown in`` World of Woofcraft'',
he likes the game ``Realm of the Tower ''. Although at times he seems almost human, he is still a dog and has many dog qualities and is very sensitive about it.
Stan, while he does not like to admit it, is also part cat and blames the fact that his dog ancestor`` married'' his one cat ancestor because it was the 1970s.
Stan has a beloved toy monkey named Robert who is his companion. Grandma James found Robert while cleaning the family room and announced that the toy was so
disgustingly filthy, it was going straight to the trash.
</item 16>

<item 17>
Bill Fagerbakke
William Mark Fagerbakke (/ ˈfeɪɡərbɑːki /; born October 4, 1957) is an American actor and voice actor. He is best known for his long - running roles as Patrick
Star in the animated series SpongeBob SquarePants and Michael ``Dauber ''Dybinski on the sitcom Coach. He also appeared in 12 episodes of the sitcom How I Met
Your Mother as Marshall Eriksen's father Marvin.
</item 17>

<item 18>
Ian Holm
Holm raised his profile in 1997 with two prominent roles, as the stressed but gentle priest Vito Cornelius in The Fifth Element and the tormented plaintiff's
lawyer in The Sweet Hereafter. In 2001 he starred in From Hell as the physician Sir William Withey Gull. The same year he appeared as Bilbo Baggins in the
blockbuster film The Lord of the Rings: The Fellowship of the Ring, having previously played Bilbo's nephew Frodo Baggins in a 1981 BBC Radio adaptation of The
Lord of the Rings. He reappeared in the trilogy in The Lord of the Rings: The Return of the King (2003), for which he shared a SAG award for Outstanding
Performance by a Cast in a Motion Picture. He reprised his role as the elder Bilbo Baggins in the movie The Hobbit: An Unexpected Journey and The Hobbit: The
Battle of the Five Armies.
</item 18>

<item 19>
Steven Zirnkilton
Steven M. Zirnkilton (born Stephen Morgan Zirnkilton; August 18, 1958) is an American voice - over actor and former politician from Maine. Zirnkilton is known
for providing the opening narration of all US shows in the Law & Order franchise. He received the job after he was originally hired by series creator Dick Wolf
for a small part on Law & Order.
</item 19>

<item 20>
Figwit
Bret McKenzie, half of the musical comedy duo Flight of the Conchords and a Wellington native, first landed a small role as an extra in The Lord of the Rings:
The Fellowship of the Ring. He appears sitting next to Aragorn during the council in Rivendell scene. When it is decided that the Ring must be destroyed, Frodo
offers to take the Ring to Mordor, and Elrond proclaims the formation of the Fellowship of the Ring. The elf was dubbed ``Figwit ''by Tolkien fan Iris Hadad;
after seeing Frodo agree to take the ring, saying`` I will take it'', the film switches to a shot where Figwit can be seen standing on the far right, and
Hadad's initial reaction was ``Frodo is grea... who is THAT?!? ''Later, Hadad corresponded with her university friend Sherry de Andres, and the two created the
first Figwit fan website, www.figwitlives.net, calling him`` Legolas for the thinking woman''.
</item 20>
=== END ITEM id=6e0188dab0f99887 ===

=== ITEM id=f665ad2a239a406b ===
Gold sentences and facts:
Sentence 0: Sir John Everett Millais, 1st Baronet ( , ; 8 June 1829 – 13 August 1896) was an English painter and illustrator who was one of the founders of the Pre-Raphaelite Brotherhood. He was a child prodigy who, aged eleven, became the youngest student to enter the Royal Academy Schools. The Pre-Raphaelite Brotherhood was founded at his family home in London, at 83 Gower Street (now number 7). Millais became the most famous exponent of the style, his painting "Christ in the House of His Parents" (1850) generating considerable controversy, and painting perhaps the embodiment of the school, "Ophelia", in 1850-51.
  Fact 0.0: Sir John Everett Millais, 1st Baronet, was born on 8 June 1829 and died on 13 August 1896.
  Fact 0.1: Millais was an English painter and illustrator.
  Fact 0.2: Millais was one of the founders of the Pre-Raphaelite Brotherhood.
  Fact 0.3: Millais was a child prodigy.
  Fact 0.4: Millais, aged eleven, became the youngest student to enter the Royal Academy Schools.
  Fact 0.5: The Pre-Raphaelite Brotherhood was founded at Millais's family home in London.
  Fact 0.6: Millais's family home was at 83 Gower Street (now number 7).
  Fact 0.7: Millais became the most famous exponent of the Pre-Raphaelite style.
  Fact 0.8: Millais's painting 'Christ in the House of His Parents' (1850) generated considerable controversy.
  Fact 0.9: Millais painted 'Ophelia' in 1850-51.
  Fact 0.10: 'Ophelia' is perhaps the embodiment of the Pre-Raphaelite school.
Sentence 1: Autumn Leaves (1856) is a painting by John Everett Millais exhibited at the Royal Academy in 1856. It was described by the critic John Ruskin as "the first instance of a perfectly painted twilight." Millais' wife Effie wrote that he had intended to create a picture that was "full of beauty and without a subject".
  Fact 1.0: Autumn Leaves (1856) is a painting by John Everett Millais.
  Fact 1.1: Autumn Leaves was exhibited at the Royal Academy in 1856.
  Fact 1.2: The critic John Ruskin described Autumn Leaves as 'the first instance of a perfectly painted twilight.'
  Fact 1.3: Millais's wife Effie wrote that he had intended to create a picture that was 'full of beauty and without a subject.'

Retrieved items:
<item 1>
Autumn Leaves (painting)
Autumn Leaves (1856) is a painting by John Everett Millais exhibited at the Royal Academy in 1856. It was described by the critic John Ruskin as "the first
instance of a perfectly painted twilight." Millais' wife Effie wrote that he had intended to create a picture that was "full of beauty and without a subject".
</item 1>

<item 2>
Mississippi Joe Callicott
Callicott was born in Nesbit, Mississippi, United States. In 1929 he played second guitar in Garfield Akers' duet recording, "Cottonfield Blues". His "Love Me
Baby Blues" has been covered by various artists, e.g. (under the title of "France Chance") by Ry Cooder. Arhoolie Records recorded Callicott commercially in the
mid-1960s. Some of his 1967 recordings (recorded by the music historian, George Mitchell) were re-released in 2003, on the Fat Possum record label. His best
known recordings are "Great Long Ways From Home" and "Hoist Your Window and Let Your Curtain Down". Callicott also recorded, as noted by one music journalist,
"his lilting "Fare Thee Well Blues.""
</item 2>

<item 3>
Harry Davenport (actor)
Harold George Bryant Davenport (January 19, 1866 -- August 9, 1949) was an American film and stage actor who worked in show business from the age of six until
his death. After a long and prolific Broadway career, he came to Hollywood in the 1930s and appeared in films, including Gone with the Wind (1939), in which he
played Dr. Meade.
</item 3>

<item 4>
Joseph Alsop
He was at work on a memoir when he died at his home in the Georgetown section of Washington, D.C., on August 28, 1989. He is buried at Indian Hill Cemetery,
Middletown, Connecticut. The memoir was published posthumously as "I've Seen the Best of It".
</item 4>

<item 5>
Quentin Jackson
Quentin "Butter" Jackson (born January 13, 1909 in Springfield, Ohio; died October 2, 1976 in New York City) was an American jazz trombonist. In the early stage
of his career he worked with Cab Calloway and was in the Duke Ellington Orchestra. Later he did notable work with Charles Mingus, Kenny Burrell, and others.
</item 5>

<item 6>
Lakshminath Bezbaroa
Lakshminath Bezbaroa has however confirmed in his auto-biography that he was born in the autumn on a full-moon night, on which ""Lakhmi Puja"" ( A Hindu
festival of worship of Goddess Lakhmi) is celebrated in India, and to mark the coincidence, he was named by his parents as ""Lakshminath"" ( A name for Vishnu,
the Hindu God and husband of Goddess Lakhmi). This autumn-festival celebrated in the full-moon of Ashvin usually falls in the month of October in any year. As
per a NASA web-site data, there was only one full-moon day in the month of November 1868 and that was on 30th but that was not the day of celebration of
"Lakshmi puja" in that year. Presently, the Assam Sahitya Sabha has settled on a date "14th October,1864", that was a full-moon night of Lakshmi Puja in
India,for his date of birth.
</item 6>

<item 7>
Say Hello 2 Heaven
Cornell wrote ``Say Hello 2 Heaven ''as a tribute to his roommate, Mother Love Bone vocalist Andrew Wood, who at the time had recently died of a heroin
overdose.
</item 7>

<item 8>
Autumn
In North America, traditionally autumn starts on September 21 and ends on December 21. It is considered to start with the September equinox (21 to 24 September)
and end with the winter solstice (21 or 22 December). Popular culture in the United States associates Labor Day, the first Monday in September, as the end of
summer and the start of autumn; certain summer traditions, such as wearing white, are discouraged after that date. As daytime and nighttime temperatures
decrease, trees shed their leaves. In traditional East Asian solar term, autumn starts on or around 8 August and ends on or about 7 November. In Ireland, the
autumn months according to the national meteorological service, Met Éireann, are September, October and November. However, according to the Irish Calendar,
which is based on ancient Gaelic traditions, autumn lasts throughout the months of August, September and October, or possibly a few days later, depending on
tradition. In Australia and New Zealand, autumn officially begins on 1 March and ends on 31 May.
</item 8>

<item 9>
Death of a Composer
The Death of a Composer is a series of ten opera libretti by Peter Greenaway dealing with the deaths of ten 20th-century composers from Anton Webern to John
Lennon. All ten composers left behind ten common clues related to their deaths. Greenaway was interested in this commonality and explored this in the operas,
each written or to be written by a different composer. Louis Andriessen finished "Rosa - A Horse Drama" in 1995. Geoffrey Fallthius is a fictional character
from Greenaway's "The Falls", a pupil of Tulse Luper. Indeed, aside from Webern and Lennon, all of the composers are fictitious.
</item 9>

<item 10>
Leo Wright
Leo Wright (December 14, 1933 in Wichita Falls, Texas – January 4, 1991 in Vienna) was an American jazz musician who played alto saxophone, flute and clarinet.
He played with Charles Mingus, Kenny Burrell, Johnny Coles, Blue Mitchell and Dizzy Gillespie in the late 1950s, early 1960s and in the late 1970s.
</item 10>
=== END ITEM id=f665ad2a239a406b ===

=== ITEM id=26ef64521c51955e ===
Gold sentences and facts:
Sentence 0: The contemporary Liberal Party generally advocates economic liberalism (see New Right). Historically, the party has supported a higher degree of economic protectionism and interventionism than it has in recent decades. However, from its foundation the party has identified itself as anti-socialist. Strong opposition to socialism and communism in Australia and abroad was one of its founding principles. The party's founder and longest-serving leader Robert Menzies envisaged that Australia's middle class would form its main constituency.
  Fact 0.0: The contemporary Liberal Party generally advocates economic liberalism.
  Fact 0.1: The contemporary Liberal Party's economic liberalism is cross-referenced to the New Right.
  Fact 0.2: Historically, the Liberal Party supported a higher degree of economic protectionism and interventionism than it has in recent decades.
  Fact 0.3: From its foundation, the Liberal Party has identified itself as anti-socialist.
  Fact 0.4: Strong opposition to socialism and communism in Australia and abroad was one of the Liberal Party's founding principles.
  Fact 0.5: The Liberal Party's founder and longest-serving leader was Robert Menzies.
  Fact 0.6: Robert Menzies envisaged that Australia's middle class would form the Liberal Party's main constituency.
Sentence 1: The UAP had been formed as a new conservative alliance in 1931, with Labor defector Joseph Lyons as its leader. The stance of Lyons and other Labor rebels against the more radical proposals of the Labor movement to deal the Great Depression had attracted the support of prominent Australian conservatives. With Australia still suffering the effects of the Great Depression, the newly formed party won a landslide victory at the 1931 Election, and the Lyons Government went on to win three consecutive elections. It largely avoided Keynesian pump-priming and pursued a more conservative fiscal policy of debt reduction and balanced budgets as a means of stewarding Australia out of the Depression. Lyons' death in 1939 saw Robert Menzies assume the Prime Ministership on the eve of war. Menzies served as Prime Minister from 1939 to 1941 but resigned as leader of the minority World War II government amidst an unworkable parliamentary majority. The UAP, led by Billy Hughes, disintegrated after suffering a heavy defeat in the 1943 election.
  Fact 1.0: The UAP was formed as a new conservative alliance in 1931.
  Fact 1.1: The UAP was led by Labor defector Joseph Lyons.
  Fact 1.2: The stance of Lyons and other Labor rebels against the more radical proposals of the Labor movement to deal with the Great Depression attracted the support of prominent Australian conservatives.
  Fact 1.3: Australia was still suffering the effects of the Great Depression.
  Fact 1.4: The newly formed UAP won a landslide victory at the 1931 Election.
  Fact 1.5: The Lyons Government went on to win three consecutive elections.
  Fact 1.6: The Lyons Government largely avoided Keynesian pump-priming.
  Fact 1.7: The Lyons Government pursued a more conservative fiscal policy of debt reduction and balanced budgets as a means of stewarding Australia out of the Depression.
  Fact 1.8: Joseph Lyons died in 1939.
  Fact 1.9: Robert Menzies assumed the Prime Ministership on the eve of war after Lyons' death in 1939.
  Fact 1.10: Robert Menzies served as Prime Minister from 1939 to 1941.
  Fact 1.11: Robert Menzies resigned as leader of the minority World War II government amidst an unworkable parliamentary majority.
  Fact 1.12: The UAP, led by Billy Hughes, disintegrated after suffering a heavy defeat in the 1943 election.

Retrieved items:
<item 1>
1959 PAP prime ministerial election
This is the only Prime Ministerial Election in Singapore history. The People's Action Party Central Executive Committee met on the victory of the 1959
Singaporean general election to elect a Prime Minister. At the end of the election, Lee Kuan Yew won by a mere 1 vote, that was voted by the then party Chairman
Toh Chin Chye
</item 1>

<item 2>
Conservative Party (UK)
The Conservative Party, officially the Conservative and Unionist Party, is a centre - right political party in the United Kingdom. It is currently the governing
party, having been so since the 2010 general election, where a coalition government with the Liberal Democrats was formed. In 2015, the Conservatives led by
David Cameron won a surprise majority and formed the first Conservative majority government since 1992. However, the 2017 snap election on Thursday 8 June
resulted in a hung parliament, and the Conservatives lost their parliamentary majority. They are reliant on the support of a Northern Irish political party, the
Democratic Unionist Party (DUP), in order to command a majority in the House of Commons through a confidence - and - supply deal. The party leader, Theresa May,
has served as both Leader of the Conservative Party and Prime Minister since 13 July 2016. It is the largest party in local government with 9,237 councillors.
The Conservative Party is one of the two major contemporary political parties in the United Kingdom, the other being its modern rival, the Labour Party.
</item 2>

<item 3>
Tony Blair
Anthony Charles Lynton Blair (born 6 May 1953) is a British politician who served as Prime Minister of the United Kingdom from 1997 to 2007 and Leader of the
Labour Party from 1994 to 2007. He is the most recent British Labour Party leader to have won a general election.
</item 3>

<item 4>
Queen Victoria
In 1839, Melbourne resigned after Radicals and Tories (both of whom Victoria detested) voted against a bill to suspend the constitution of Jamaica. The bill
removed political power from plantation owners who were resisting measures associated with the abolition of slavery. The Queen commissioned a Tory, Sir Robert
Peel, to form a new ministry. At the time, it was customary for the prime minister to appoint members of the Royal Household, who were usually his political
allies and their spouses. Many of the Queen's ladies of the bedchamber were wives of Whigs, and Peel expected to replace them with wives of Tories. In what
became known as the bedchamber crisis, Victoria, advised by Melbourne, objected to their removal. Peel refused to govern under the restrictions imposed by the
Queen, and consequently resigned his commission, allowing Melbourne to return to office.
</item 4>

<item 5>
Liberal Party of Australia
The contemporary Liberal Party generally advocates economic liberalism (see New Right). Historically, the party has supported a higher degree of economic
protectionism and interventionism than it has in recent decades. However, from its foundation the party has identified itself as anti-socialist. Strong
opposition to socialism and communism in Australia and abroad was one of its founding principles. The party's founder and longest-serving leader Robert Menzies
envisaged that Australia's middle class would form its main constituency.
</item 5>

<item 6>
David Lloyd George
David Lloyd George, 1st Earl Lloyd-George of Dwyfor, (17 January 1863 – 26 March 1945) was a British statesman and Liberal Party politician. He was the last
Liberal to serve as Prime Minister of the United Kingdom.
</item 6>

<item 7>
Hung parliament
Since the elections of 1929, there have been three general elections that resulted in hung parliaments in the UK.  The first was the election in February 1974,
and the ensuing parliament lasted only until October. The second was the May 2010 election, the result of which was a hung parliament with the Conservative
party as the largest single party. The results for the 3 main parties were: Conservatives 306, Labour 258, Liberal Democrats 57. The third one resulted from the
snap election held in June 2017 that had been called for by Theresa May in order to strengthen her majority heading into Brexit negotiations later in 2017.
However, this election backfired on May and her Conservative Party, resulting in a hung parliament after the snap election.The formation of the coalition
resulting from the 2010 election led to the Fixed-term Parliaments Act 2011, which instituted fixed five-year Parliaments and transferred the power to call
early elections from the Prime Minister to Parliament itself.
</item 7>

<item 8>
Victoria (Australia)
The Premier of Victoria is the leader of the political party or coalition with the most seats in the Legislative Assembly. The Premier is the public face of
government and, with cabinet, sets the legislative and political agenda. Cabinet consists of representatives elected to either house of parliament. It is
responsible for managing areas of government that are not exclusively the Commonwealth's, by the Australian Constitution, such as education, health and law
enforcement. The current Premier of Victoria is Daniel Andrews.
</item 8>

<item 9>
History of the Liberal Party of Canada
The Liberals are descended from the mid-19th century Reformers who agitated for responsible government throughout British North America. These included George
Brown, Robert Baldwin, William Lyon Mackenzie and the Clear Grits in Upper Canada, Joseph Howe in Nova Scotia, and the Patriotes and Rouges in Lower Canada led
by figures such as Louis - Joseph Papineau. The Clear Grits and Parti rouge sometimes functioned as a united bloc in the legislature of the Province of Canada
beginning in 1854, and a united Liberal Party combining both English and French Canadian members was formed in 1861.
</item 9>

<item 10>
Queen Victoria
Victoria was pleased when Gladstone resigned in 1885 after his budget was defeated. She thought his government was "the worst I have ever had", and blamed him
for the death of General Gordon at Khartoum. Gladstone was replaced by Lord Salisbury. Salisbury's government only lasted a few months, however, and Victoria
was forced to recall Gladstone, whom she referred to as a "half crazy & really in many ways ridiculous old man". Gladstone attempted to pass a bill granting
Ireland home rule, but to Victoria's glee it was defeated. In the ensuing election, Gladstone's party lost to Salisbury's and the government switched hands
again.
</item 10>

<item 11>
Victorian era
Victorian era 1837 -- 1901 Queen Victoria by Bassano (1887) Preceded by Regency era Followed by Edwardian era Monarch Victoria Leader (s) Lord Melbourne Sir
Robert Peel Lord John Russell Lord Derby Lord Aberdeen Lord Palmerston Benjamin Disraeli William Ewart Gladstone Lord Salisbury Lord Rosebery
</item 11>

<item 12>
Liberal Party of Australia
The UAP had been formed as a new conservative alliance in 1931, with Labor defector Joseph Lyons as its leader. The stance of Lyons and other Labor rebels
against the more radical proposals of the Labor movement to deal the Great Depression had attracted the support of prominent Australian conservatives. With
Australia still suffering the effects of the Great Depression, the newly formed party won a landslide victory at the 1931 Election, and the Lyons Government
went on to win three consecutive elections. It largely avoided Keynesian pump-priming and pursued a more conservative fiscal policy of debt reduction and
balanced budgets as a means of stewarding Australia out of the Depression. Lyons' death in 1939 saw Robert Menzies assume the Prime Ministership on the eve of
war. Menzies served as Prime Minister from 1939 to 1941 but resigned as leader of the minority World War II government amidst an unworkable parliamentary
majority. The UAP, led by Billy Hughes, disintegrated after suffering a heavy defeat in the 1943 election.
</item 12>

<item 13>
Hung parliament
This was the idea of the Deputy Prime Minister Nick Clegg, then the leader of the Liberal Democrats, who said that this would stop the Prime Minister and leader
of the Conservative Party, David Cameron, from calling a snap election to end the hung parliament, as many other Conservatives had requested.
</item 13>

<item 14>
History of Australia
Politically, Robert Menzies and the Liberal Party of Australia dominated much of the immediate post war era, defeating the Labor government of Ben Chifley in
1949, in part over a Labor proposal to nationalise banks and following a crippling coal strike led by the Australian Communist Party. Menzies became the
country's longest-serving Prime Minister and the Liberal party, in coalition with the rural based Country Party, won every federal election until 1972.
</item 14>

<item 15>
Australia Day 2012 protests
The Australia Day Protests of 2012 began with a commemoration at the Aboriginal Tent Embassy in Canberra to mark its 40th Anniversary and culminated in a
security scare which saw the Prime Minister and Opposition Leader of Australia escorted from a nearby Canberra venue amidst rowdy protesters. The protesters had
been advised of the leaders' whereabouts and misinformed of a statement by the opposition leader in relation to the Tent Embassy by a union official who had
received information about Abbott's statement and whereabouts from the prime minister's office.
</item 15>

<item 16>
Liberal Party of Australia
Through 2010, the party improved its vote in the Tasmanian and South Australian state elections and achieved state government in Victoria. In March 2011, the
New South Wales Liberal-National Coalition led by Barry O'Farrell won government with the largest election victory in post-war Australian history at the State
Election. In Queensland, the Liberal and National parties merged in 2008 to form the new Liberal National Party of Queensland (registered as the Queensland
Division of the Liberal Party of Australia). In March 2012, the new party achieved Government in an historic landslide, led by former Brisbane Lord Mayor,
Campbell Newman.
</item 16>

<item 17>
Frank Forde
Francis Michael Forde (18 July 1890 -- 28 January 1983) was an Australian politician who served as Prime Minister of Australia from 6 to 13 July 1945. He held
office after the death of John Curtin, and is the shortest - serving prime minister in Australia's history.
</item 17>

<item 18>
Political party
The modern Conservative Party was created out of the 'Pittite' Tories of the early 19th century. In the late 1820s disputes over political reform broke up this
grouping. A government led by the Duke of Wellington collapsed amidst dire election results. Following this disaster Robert Peel set about assembling a new
coalition of forces. Peel issued the Tamworth Manifesto in 1834 which set out the basic principles of Conservatism; – the necessity in specific cases of reform
in order to survive, but an opposition to unnecessary change, that could lead to "a perpetual vortex of agitation". Meanwhile, the Whigs, along with free trade
Tory followers of Robert Peel, and independent Radicals, formed the Liberal Party under Lord Palmerston in 1859, and transformed into a party of the growing
urban middle-class, under the long leadership of William Ewart Gladstone.
</item 18>

<item 19>
Labour Party (UK)
The Communist Party of Great Britain was refused affiliation to the Labour Party between 1921 and 1923. Meanwhile, the Liberal Party declined rapidly, and the
party also suffered a catastrophic split which allowed the Labour Party to gain much of the Liberals' support. With the Liberals thus in disarray, Labour won
142 seats in 1922, making it the second largest political group in the House of Commons and the official opposition to the Conservative government. After the
election the now-rehabilitated Ramsay MacDonald was voted the first official leader of the Labour Party.
</item 19>

<item 20>
2017 Conservative Party of Canada leadership election
The 2017 Conservative Party of Canada leadership election was held on May 27, 2017. Party members chose Andrew Scheer as leader, replacing Stephen Harper, who
led the Conservative Party of Canada as its leader from 2004 following the merger of the Canadian Alliance and Progressive Conservative parties. Harper led the
party through five federal elections: the party increased its seat count in the House of Commons in 2004, formed two minority governments in 2006, and 2008, and
then a majority government in 2011. Following the defeat of the party in the 2015 federal election on October 19, Harper tendered his resignation as party
leader. In a statement, Conservative Party President Harry Walsh said he had spoken to Harper, ``and he has instructed me to reach out to the newly elected
parliamentary caucus to appoint an Interim Leader and to implement the leadership selection process. ''
</item 20>
=== END ITEM id=26ef64521c51955e ===

=== ITEM id=8c8ef7b27f791a4d ===
Gold sentences and facts:
Sentence 0: The third generation began including a 30-pin dock connector, allowing for FireWire or USB connectivity. This provided better compatibility with non-Apple machines, as most of them did not have FireWire ports at the time. Eventually Apple began shipping iPods with USB cables instead of FireWire, although the latter was available separately. As of the first-generation iPod Nano and the fifth-generation iPod Classic, Apple discontinued using FireWire for data transfer (while still allowing for use of FireWire to charge the device) in an attempt to reduce cost and form factor. As of the second-generation iPod Touch and the fourth-generation iPod Nano, FireWire charging ability has been removed. The second-, third-, and fourth-generation iPod Shuffle uses a single 3.5 mm minijack phone connector which acts as both a headphone jack and a data port for the dock.
  Fact 0.0: The third generation of the iPod began including a 30-pin dock connector.
  Fact 0.1: The 30-pin dock connector allowed for FireWire or USB connectivity.
  Fact 0.2: The 30-pin dock connector provided better compatibility with non-Apple machines.
  Fact 0.3: Most non-Apple machines did not have FireWire ports at the time.
  Fact 0.4: Eventually Apple began shipping iPods with USB cables instead of FireWire.
  Fact 0.5: FireWire cables were still available separately for iPods.
  Fact 0.6: As of the first-generation iPod Nano and the fifth-generation iPod Classic, Apple discontinued using FireWire for data transfer.
  Fact 0.7: As of the first-generation iPod Nano and the fifth-generation iPod Classic, Apple still allowed FireWire to charge the device.
  Fact 0.8: Apple discontinued FireWire data transfer on those models in an attempt to reduce cost and form factor.
  Fact 0.9: As of the second-generation iPod Touch and the fourth-generation iPod Nano, FireWire charging ability has been removed.
  Fact 0.10: The second-, third-, and fourth-generation iPod Shuffle uses a single 3.5 mm minijack phone connector.
  Fact 0.11: On the second-, third-, and fourth-generation iPod Shuffle, the single 3.5 mm minijack acts as both a headphone jack and a data port for the dock.
Sentence 1: The original USB 1.0 specification, which was introduced in January 1996, defined data transfer rates of 1.5 Mbit/s "Low Speed" and 12 Mbit/s "Full Speed". Microsoft Windows 95, OSR 2.1 provided OEM support for the devices. The first widely used version of USB was 1.1, which was released in September 1998. The 12 Mbit/s data rate was intended for higher-speed devices such as disk drives, and the lower 1.5 Mbit/s rate for low data rate devices such as joysticks. Apple Inc.'s iMac was the first mainstream product with USB and the iMac's success popularized USB itself. Following Apple's design decision to remove all legacy ports from the iMac, many PC manufacturers began building legacy-free PCs, which led to the broader PC market using USB as a standard.
  Fact 1.0: The original USB 1.0 specification was introduced in January 1996.
  Fact 1.1: The original USB 1.0 specification defined data transfer rates of 1.5 Mbit/s 'Low Speed'.
  Fact 1.2: The original USB 1.0 specification defined data transfer rates of 12 Mbit/s 'Full Speed'.
  Fact 1.3: Microsoft Windows 95, OSR 2.1 provided OEM support for USB devices.
  Fact 1.4: The first widely used version of USB was 1.1.
  Fact 1.5: USB 1.1 was released in September 1998.
  Fact 1.6: The 12 Mbit/s data rate was intended for higher-speed devices such as disk drives.
  Fact 1.7: The 1.5 Mbit/s data rate was intended for low data rate devices such as joysticks.
  Fact 1.8: Apple Inc.'s iMac was the first mainstream product with USB.
  Fact 1.9: The iMac's success popularized USB itself.
  Fact 1.10: Apple removed all legacy ports from the iMac.
  Fact 1.11: Following Apple's removal of all legacy ports from the iMac, many PC manufacturers began building legacy-free PCs.
  Fact 1.12: The move to legacy-free PCs led to the broader PC market using USB as a standard.

Retrieved items:
<item 1>
IPod
BMW released the first iPod automobile interface, allowing drivers of newer BMW vehicles to control an iPod using either the built-in steering wheel controls or
the radio head-unit buttons. Apple announced in 2005 that similar systems would be available for other vehicle brands, including Mercedes-Benz, Volvo, Nissan,
Toyota, Alfa Romeo, Ferrari, Acura, Audi, Honda, Renault, Infiniti and Volkswagen. Scion offers standard iPod connectivity on all their cars.
</item 1>

<item 2>
IPod
Apple did not develop the iPod software entirely in-house, instead using PortalPlayer's reference platform based on two ARM cores. The platform had rudimentary
software running on a commercial microkernel embedded operating system. PortalPlayer had previously been working on an IBM-branded MP3 player with Bluetooth
headphones. Apple contracted another company, Pixo, to help design and implement the user interface under the direct supervision of Steve Jobs. As development
progressed, Apple continued to refine the software's look and feel. Starting with the iPod Mini, the Chicago font was replaced with Espy Sans. Later iPods
switched fonts again to Podium Sans—a font similar to Apple's corporate font, Myriad. iPods with color displays then adopted some Mac OS X themes like Aqua
progress bars, and brushed metal meant to evoke a combination lock. In 2007, Apple modified the iPod interface again with the introduction of the
sixth-generation iPod Classic and third-generation iPod Nano by changing the font to Helvetica and, in most cases, splitting the screen in half by displaying
the menus on the left and album artwork, photos, or videos on the right (whichever was appropriate for the selected item).
</item 2>

<item 3>
IPod
The third-generation iPod had a weak bass response, as shown in audio tests. The combination of the undersized DC-blocking capacitors and the typical
low-impedance of most consumer headphones form a high-pass filter, which attenuates the low-frequency bass output. Similar capacitors were used in the
fourth-generation iPods. The problem is reduced when using high-impedance headphones and is completely masked when driving high-impedance (line level) loads,
such as an external headphone amplifier. The first-generation iPod Shuffle uses a dual-transistor output stage, rather than a single capacitor-coupled output,
and does not exhibit reduced bass response for any load.
</item 3>

<item 4>
IPod
Apple introduced a new 8-pin dock connector, named Lightning, on September 12, 2012 with their announcement of the iPhone 5, the fifth generation iPod Touch,
and the seventh generation iPod Nano, which all feature it. The new connector replaces the older 30-pin dock connector used by older iPods, iPhones, and iPads.
Apple Lightning cables have pins on both sides of the plug so it can be inserted with either side facing up.
</item 4>

<item 5>
IOS version history
Current versions Version Build Processor support Application support Kernel Release date Device end - of - life iPad iPhone iPod Touch 3.1. 3 7E18 32 - bit ARM
32 - bit ARM 32 - bit 000000002010 - 02 - 02 - 0000 Feb 2, 2010 N / A 1st gen 4.2. 1 8C148 000000002010 - 11 - 22 - 0000 Nov 22, 2010 N / A 3G 5.1. 1 9B206
000000002012 - 05 - 07 - 0000 May 7, 2012 1st gen N / A 6.1. 6 10B500 000000002014 - 02 - 21 - 0000 Feb 21, 2014 N / A 3GS 7.1.
</item 5>

<item 6>
USB
The original USB 1.0 specification, which was introduced in January 1996, defined data transfer rates of 1.5 Mbit/s "Low Speed" and 12 Mbit/s "Full Speed".
Microsoft Windows 95, OSR 2.1 provided OEM support for the devices. The first widely used version of USB was 1.1, which was released in September 1998. The 12
Mbit/s data rate was intended for higher-speed devices such as disk drives, and the lower 1.5 Mbit/s rate for low data rate devices such as joysticks. Apple
Inc.'s iMac was the first mainstream product with USB and the iMac's success popularized USB itself. Following Apple's design decision to remove all legacy
ports from the iMac, many PC manufacturers began building legacy-free PCs, which led to the broader PC market using USB as a standard.
</item 6>

<item 7>
IPod Nano
Apple updated the Nano again on September 5, 2007. It also is the most like the iPod Classic. The third - generation Nano featured a 2 - inch (51 mm) QVGA (320
x 240) screen and a shorter, wider, heavier design, with new colors. New features included browsing via Cover Flow, a new user interface, video playback, and
support for new iPod Games. Users had to repurchase games bought a month before the debut of the new iPod as they were not supported. The Nano was announced in
a 4 GB version coming in silver and an 8 GB version coming in silver, turquoise, mint green, black, and Product Red. The battery lasted for approx. 24 hours on
audio playback and approx. 5 hours on video playback. On January 22, 2008, Apple released a pink version of the 8 GB iPod Nano.
</item 7>

<item 8>
IPod Nano
The iPod Nano (stylized and marketed as iPod nano) is a portable media player designed and marketed by Apple Inc. The first generation model was introduced on
September 7, 2005, as a replacement for the iPod Mini, using flash memory for storage. The iPod Nano went through several differing models, or generations,
since its introduction. Apple discontinued the iPod Nano on July 27, 2017, citing lack of consumer interest in the product resulting in poor sales.
</item 8>

<item 9>
IPod
The third generation began including a 30-pin dock connector, allowing for FireWire or USB connectivity. This provided better compatibility with non-Apple
machines, as most of them did not have FireWire ports at the time. Eventually Apple began shipping iPods with USB cables instead of FireWire, although the
latter was available separately. As of the first-generation iPod Nano and the fifth-generation iPod Classic, Apple discontinued using FireWire for data transfer
(while still allowing for use of FireWire to charge the device) in an attempt to reduce cost and form factor. As of the second-generation iPod Touch and the
fourth-generation iPod Nano, FireWire charging ability has been removed. The second-, third-, and fourth-generation iPod Shuffle uses a single 3.5 mm minijack
phone connector which acts as both a headphone jack and a data port for the dock.
</item 9>

<item 10>
IOS version history
Current versions Version Build Processor support Application support Kernel Release date Device end - of - life iPad iPhone iPod Touch 3.1. 3 7E18 32 - bit ARM
Feb 2, 2010 N / A 1st gen 4.2. 1 8C148 Nov 22, 2010 3G 5.1. 1 9B206 May 7, 2012 1st gen N / A 6.1. 6 10B500 Feb 21, 2014 N / A 3GS 7.1. 2 11D257 32 / 64 - bit
ARM Jun 30, 2014 N / A 9.3. 5 13G36 Aug 25, 2016 2, 3, Mini 1 4S 5 10.3. 3 14G60 Jul 19, 2017 5, 5C N / A 11.4.
</item 10>
=== END ITEM id=8c8ef7b27f791a4d ===
