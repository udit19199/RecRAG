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

=== ITEM id=0c3ca862ec85ab17 ===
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
The Hobbit
The Hobbit, or There and Back Again is a children's fantasy novel by English author J. R. R. Tolkien. It was published on 21 September 1937 to wide critical
acclaim, being nominated for the Carnegie Medal and awarded a prize from the "New York Herald Tribune" for best juvenile fiction. The book remains popular and
is recognized as a classic in children's literature.
</item 1>

<item 2>
Neil Patrick Harris
Neil Patrick Harris (born June 15, 1973) is an American actor, comedian, magician, and singer, known primarily for his comedy roles on television and his
dramatic and musical stage roles. On television, he is known for playing the title character on Doogie Howser, M.D. (1989 -- 1993), Barney Stinson on How I Met
Your Mother (2005 -- 2014, for which he was nominated for four Emmy Awards), and Count Olaf on A Series of Unfortunate Events (2017 onward).
</item 2>

<item 3>
The Hobbit (South Park)
"The Hobbit" is the tenth and final episode in the seventeenth season of the American animated television series "South Park". The 247th episode of the series
overall, it premiered on Comedy Central in the United States on December 11, 2013. The story centers upon Wendy Testaburger's attempts to raise awareness of
media impact on body image, which leads to a crusade by rapper Kanye West to convince the world that his fiancée, Kim Kardashian, is not a hobbit. The episode
received largely positive reviews from critics, who praised Wendy's story arc and the return of West.
</item 3>

<item 4>
Guardians of the Galaxy (film)
Perlman began working on the screenplay in 2009. Producer Kevin Feige first publicly mentioned Guardians of the Galaxy as a potential film in 2010 and Marvel
Studios announced it was in active development at the San Diego Comic - Con International in July 2012. Gunn was hired to write and direct the film that
September. In February 2013, Pratt was hired to play Peter Quill / Star - Lord, and the supporting cast members were subsequently confirmed. Principal
photography began in July 2013 at Shepperton Studios in England, with filming continuing in London before wrapping up in October 2013. Post-production was
finished on July 7, 2014.
</item 4>

<item 5>
Dog with a Blog
The Voice of ``Stan ''(Stephen Full) is the James - Jennings family's new dog who blogs and talks. He keeps his secret of talking from Ellen and Bennett, and
the only people who know that Stan can talk are Avery, Tyler, Chloe, Karl, and Grandma James. Stan hates noisy pomeranians and has a deep love of poodles. It is
shown that Avery is his favorite child which is also based on the fact they talk to each other the most of the three kids. As shown in`` World of Woofcraft'',
he likes the game ``Realm of the Tower ''. Although at times he seems almost human, he is still a dog and has many dog qualities and is very sensitive about it.
Stan, while he does not like to admit it, is also part cat and blames the fact that his dog ancestor`` married'' his one cat ancestor because it was the 1970s.
Stan has a beloved toy monkey named Robert who is his companion. Grandma James found Robert while cleaning the family room and announced that the toy was so
disgustingly filthy, it was going straight to the trash.
</item 5>

<item 6>
Alan Roach
Alan Roach is an American sports announcer and radio personality. He currently is the public address announcer for the Minnesota Vikings, Colorado Avalanche,
and Colorado Rapids. Roach is also the voice of NFL events worldwide, and a public address announcer at 5 Olympic Games. He was the voice of the underground
train system in Denver International Airport. His announcing credits include 8 Super Bowls, 5 Olympic gold medal hockey games, and multiple All-Star games for
the National Football League, National Hockey League, and Major League Baseball.
</item 6>

<item 7>
Jamieson Price
Jamieson Kent Price (born April 28, 1961) is an American voice actor, best known for his deep and booming voice for numerous anime and video games. He is known
as the voice of Largo the Black Lion in "Tales of the Abyss", Iron Tager from the "BlazBlue" series, the Count of Monte Cristo in "Gankutsuou", Ovan in
".hack//G.U.", and Galbalan, the main villain of "" and Milton Grimm from "Ever After High". Price also had a part in the 2000 movie "The Patriot".
</item 7>

<item 8>
Gollum
Gollum is a fictional character from J. R. R. Tolkien's legendarium. He was introduced in the 1937 fantasy novel "The Hobbit", and became an important character
in its sequel, "The Lord of the Rings". Gollum was a Stoor Hobbit of the River-folk, who lived near the Gladden Fields. Originally known as Sméagol, he was
corrupted by the One Ring and later named Gollum after his habit of making "a horrible swallowing noise in his throat".
</item 8>

<item 9>
Mickey Mouse Clubhouse
Wayne Allwine as Mickey Mouse and Martian Mickey (2006 -- 09) Bret Iwan as Mickey Mouse, Martian Mickey, and Count Mickula (2009 -- 16) Russi Taylor as Minnie
Mouse, Martian Minnie, and Quoodles Tony Anselmo as Donald Duck Tress MacNeille as Daisy Duck, Chip, Baby Red Bird, and Mommy Red Bird Bill Farmer as Goofy,
Pluto, Goofbot, and Goofles Rob Paulsen as Toodles
</item 9>

<item 10>
Sterling Holloway
Sterling Price Holloway Jr. (January 4, 1905 -- November 22, 1992) was an American character actor and voice actor who appeared in over 100 films and 40
television shows. He was also a voice actor for The Walt Disney Company, well known for his distinctive tenor voice, and served as the original voice of the
title character in Walt Disney's Winnie the Pooh.
</item 10>

<item 11>
Digory Kirke
In the 2005 film The Chronicles of Narnia: The Lion, the Witch and the Wardrobe, he is played as an adult by Jim Broadbent.
</item 11>

<item 12>
Stan Andrews
Stan Andrews (April 17, 1917 in Lynn, Massachusetts – June 10, 1995 in Bradenton, Florida) was an American baseball catcher who played from 1939 to 1945 for the
Boston Bees, Brooklyn Dodgers and Philadelphia Phillies.
</item 12>

<item 13>
Stephen Russell
Stephen Russell is an American actor, writer, theater director, and voice actor best known for his voice acting in the "Thief" video game series as the
protagonist Garrett and the Mister Handys in the "Fallout" series.
</item 13>

<item 14>
Clifford the Big Red Dog (TV series)
The TV series takes place in the fictional island of Birdwell Island, where Clifford lives. The name is inspired by Norman Bridwell, the author of the books,
but is spelled different. It is in Vermont.
</item 14>

<item 15>
How I Met Your Mother
Bob Saget as Future Ted Mosby (voice only, uncredited), Ted's future self, telling his children the story of how he met their mother, in the year 2030.
</item 15>

<item 16>
List of American Dad! characters
Barry Robinson (voiced by Eddie Kaye Thomas for the normal voice, Craig Ferguson for the evil voice) -- Steve's morbidly obese friend, who has an inarticulate,
strident, and sloppy vocal quality. Stan disdains Barry, often impulsively yelling insults at him about his weight without even knowing why. Like Snot, Barry
can speak Klingon and seems to be able to read Quenya. Barry apparently has a fetish for Miss Piggy. His borderline mentally retarded and innocent personality
is the result of powerful anti-psychotic pills. In ``one episode ''after stopping his medication regimen, Barry turns into a deranged and demonic mastermind,
speaking in a low - pitched voice`` like Gary Oldman'', framing Steve for the destruction of Stan's beloved commemorative plates. Barry did this in an attempt
to replace Steve within his immediate family. Barry's madness grows worse over the episode, culminating with him trying to eliminate everyone that might get
between himself and Stan. Steve ultimately tricks Barry into taking his medication, reverting him back to his usual self.
</item 16>

<item 17>
Shrek
Mike Myers as Shrek Eddie Murphy as Donkey Cameron Diaz as Princess Fiona John Lithgow as Lord Farquaad Vincent Cassel as ``Monsieur ''Robin Hood Conrad Vernon
as Gingerbread Man Chris Miller as Geppetto / Magic Mirror Cody Cameron as Pinocchio / The Three Little Pigs Simon J. Smith as Three Blind Mice Christopher
Knights as Three Blind Mice and Thelonius Aron Warner as Big Bad Wolf Jim Cummings as Captain of the Guards Kathleen Freeman as Old Woman (Donkey's ex-owner)
Andrew Adamson as Duloc Mascot (a man dressed in a suit that looks like Lord Farquaad) Bobby Block as Baby Bear from the Three Bears Michael Galasso as Peter
Pan Elisa Gabrielli as additional voices
</item 17>

<item 18>
John de Lancie
John de Lancie (born March 20, 1948) is an American actor, comedian, director, producer, writer, singer, musician, and voice artist, best known for his role as
Q in Star Trek: The Next Generation (1987 -- 94), Star Trek: Deep Space Nine (1993 -- 99), and Star Trek: Voyager (1995 -- 2001) and the voice of Discord in My
Little Pony: Friendship Is Magic (2010 -- present).
</item 18>

<item 19>
Herbert (Family Guy)
John Herbert Family Guy character First appearance ``To Love and Die in Dixie ''Created by Seth MacFarlane Voiced by Mike Henry Information Full name John
Herbert Gender Male Occupation U.S Army Air force pilot in World War II Nationality American
</item 19>

<item 20>
Donald Stewart (actor)
Donald Stewart (19101966) was an American actor and singer who settled and worked in the United Kingdom. After training at the American Academy of Dramatic Arts
and several appearances in Broadway musicals (including ""), Stewart moved to England. He performed in revue, and became a leading man in several British films
of the 1940s including "The Peterville Diamond" (1942) and "One Exciting Night" (1944). During the 1950s he appeared in character roles in films and
increasingly on television. He was married to the actress Renée Houston, whom he met filming "Fine Feathers" (1937).
</item 20>

<item 21>
List of Adventures in Odyssey characters
John Avery Whittaker, voiced by Hal Smith (1987 -- 1994), Paul Herlinger (1996 -- 2008), and Andre Stojka (2009 -), often known as ``Whit, ''is the main
fictional character of Adventures in Odyssey and the namesake of Odyssey's most famous attraction, Whit's End. He is viewed as a spiritual Christian leader to
the children, and adults also, in Odyssey. He was originally voiced by Hal Smith, but after Smith's death in 1994, the character of Whit left Odyssey to lead an
archaeological mission in Israel for the Universal Press Foundation. Whit returned to Odyssey in 1996; he had been voiced by Paul Herlinger until 2008. Andre
Stojka took the role following Herlinger's retirement. This is the second character voiced by Stojka that was previously voiced by Hal Smith (the first being
Owl from Disney's Winnie the Pooh franchise, with Stojka having voiced the character from 1997 to 2006).
</item 21>

<item 22>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is known for voicing the role of Lois Griffin on the
animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 22>

<item 23>
Thurl Ravenscroft
Thurl Arthur Ravenscroft (/ ˈθɜːrl ˈreɪvənzkrɒft /; February 6, 1914 -- May 22, 2005) was an American voice actor and bass singer known as the booming voice
behind Tony the Tiger in Kellogg's Frosted Flakes for more than five decades. He was also the uncredited vocalist for the song ``You're a Mean One, Mr. Grinch
''from the classic Christmas television special, Dr. Seuss' How the Grinch Stole Christmas!
</item 23>

<item 24>
Mickey Mouse
Mickey Mouse First appearance Steamboat Willie November 18, 1928 Created by Walt Disney Ub Iwerks Voiced by Walt Disney (1928 -- 1966) Carl W. Stalling (1929)
Clarence Nash (1934) Jimmy MacDonald (1947 -- 1977) Wayne Allwine (1977 -- 2009) Les Perkins (1986 -- 1987) Bret Iwan (2009 -- present) Chris Diamantopoulos
(2013 -- present) (see voice actors) Developed by Floyd Gottfredson Les Clark Fred Moore Information Full name Michael Mouse Aliases Bob Cratchit King Mickey
Mickey (Wizards of Mickey) Species Mouse Gender Male Occupation Detective (MM Mickey Mouse Mystery Magazine) Family Mickey Mouse family Significant other (s)
Minnie Mouse Pet dog Pluto
</item 24>

<item 25>
Gustaf Skarsgård
Gustaf Skarsgård was born in Stockholm, Sweden, to Swedish actor Stellan Skarsgård and his first wife, My, a physician. He has five siblings: Alexander, Sam,
Bill, Eija and Valter, and two half-brothers Ossian and Kolbjörn from his father's second wife, Megan Everett. Alexander, Bill, and Valter are also actors. His
godfather is Swedish actor Peter Stormare.
</item 25>

<item 26>
Clancy Brown
Clarence J. ``Clancy ''Brown III (born January 5, 1959) is an American actor and voice actor known for his roles as the Kurgan in the fantasy film Highlander
(1986), Captain Byron Hadley in the prison drama film The Shawshank Redemption (1994) and Brother Justin Crowe in the television series Carnivàle (2003 --
2005). Brown has also provided his voice to many films, television series, and video games, including Lex Luthor in various media, Doctor Neo Cortex in the
Crash Bandicoot video game series, and Mr. Krabs in the animated series SpongeBob SquarePants.
</item 26>

<item 27>
Roy Dotrice
Roy Dotrice, OBE (born 26 May 1923) is a British actor known for his Tony Award - winning Broadway performance in the revival of A Moon for the Misbegotten.
Film audiences know him best for his role as Leopold Mozart in the Oscar - winning film Amadeus. He is also known for narrating the audio book versions of the A
Song of Ice and Fire series.
</item 27>

<item 28>
Fred Gwynne
Fred Gwynne's performance as Jud Crandall in Pet Sematary was based on author Stephen King himself, who is only an inch shorter than the actor, and uses a
similarly thick Maine dialect. Gwynne also had roles in the movies Simon, On the Waterfront, So Fine, Disorganized Crime, The Cotton Club, Captains Courageous,
The Secret of My Success, Water, Ironweed, Fatal Attraction and The Boy Who Could Fly. Despite his misgiving about having been typecast, he also agreed to
reprise the role of Herman Munster for the 1981 TV reunion movie The Munsters' Revenge. Gwynne played Judge Chamberlain Haller in his last film, the 1992 comedy
My Cousin Vinny. As a Yale Law School - educated judge in the film, he used a Southern accent in his verbal sparring with Joe Pesci's character, Vincent ``Vinny
''Gambini.
</item 28>

<item 29>
The Lord of the Rings (film series)
The Lord of the Rings The poster for the series is a montage that features a range of characters and scenes from all three films Directed by Peter Jackson
Produced by Peter Jackson Barrie M. Osborne Fran Walsh Tim Sanders Screenplay by Peter Jackson Fran Walsh Philippa Boyens Stephen Sinclair (The Two Towers)
Based on The Lord of the Rings by J.R.R.
</item 29>

<item 30>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' animated feature film The Lion King (1994). The character is voiced by Jeremy Irons while his
singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his singing voice. Subsequently,
Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in which he is voiced entirely by Cummings, and has a non
speaking role in The Lion King 11⁄2 as well as appearing in the Broadway musical adaptation of the film, in which the role of Scar was originated by John
Vickery.
</item 30>

<item 31>
Peter Ostrum
Peter Gardner Ostrum (/ ˈpiːtər ˈoʊstrəm /; born November 1957) is an American veterinarian and former child actor whose only film role was as Charlie Bucket in
the 1971 motion picture Willy Wonka & the Chocolate Factory.
</item 31>

<item 32>
Secret of the Wings
Jeff Bennett as Clank, a large tinker fairy. Jane Horrocks as Fairy Mary, the oversee of all tinker fairies. Jodi Benson as Healing Fairy. Kari Wahlgren as
Receptionist. Thomas Lennon as Reading Fairy. Ben Diskin as Slush, a Glacier Fairy. Jesse McCartney as Terence, a dust fairy. Jeff Bennett as Fairy Gary, the
oversee of all dust fairy. Kathy Najimy as The Minister of Summer. John DiMaggio as The Minister of Autumn. Steve Valentine as The Minister of Spring. Dee
Bradley Baker as Cheese / Fiona / Blaze. Anjelica Huston as Queen Clarion, the queen of all Pixie Hollow and Lord Milori's love interest.
</item 32>

<item 33>
Isildur
Isildur is a fictional character in J. R. R. Tolkien's legendarium. He appears in the author's books "The Lord of the Rings", "The Silmarillion", and
"Unfinished Tales".
</item 33>

<item 34>
Galadriel
In Peter Jackson's Lord of the Rings trilogy and The Hobbit prequel trilogy, Galadriel is played by Cate Blanchett. In the movies, other than possessing the
Ring Nenya, Galadriel displays an ability to communicate with others telepathically and to assume a radiant and terrifying appearance.
</item 34>

<item 35>
John Bell (Scottish actor)
John Bell (born October 20, 1997) is a Scottish actor who played Bain in two installments of the Hobbit film series, Angus in Battleship, Helius in Wrath of the
Titans and as Toby Coleman in Tracy Beaker Returns.
</item 35>

<item 36>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015) and Captain America: Civil War
(2016), for which he garnered praise. He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and
director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and
Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 36>

<item 37>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Antonio Banderas as Burger Beard, the pirate who stole the Krabby Patty formula Matt Berry as the voice of Bubbles, a time - traveling dolphin
Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as the voice of Perch Perkins and other fish characters Nolan North as the voice of
Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 37>

<item 38>
Paddington (film)
Paddington is a 2014 live - action animated comedy film written and directed by Paul King from a story by King and Hamish McColl and produced by David Heyman.
Based on the stories of the character Paddington Bear created by Michael Bond, the film stars Ben Whishaw as the voice of the title character, with Hugh
Bonneville, Sally Hawkins, Julie Walters, Jim Broadbent, Peter Capaldi, and Nicole Kidman in live - action roles. The film tells the story of the eponymous
character Paddington, an anthropomorphic bear who migrates from the jungles of Peru to the streets of London, where he is adopted by the Brown family. Kidman
plays the role of a taxidermist, who attempts to add him to her collection.
</item 38>

<item 39>
Boomhauer
Jeffrey Dexter ``Jeff ''Boomhauer III, commonly referred to as Boomhauer, is a fictional character in the Fox animated series King of the Hill. The character is
voiced by series creator Mike Judge, and is best known for his fast - paced voice and nearly incomprehensible speech.
</item 39>

<item 40>
Christopher Knights
Christopher Knights is an English voice actor, film editor and camera operator best known for providing the voice of Private the Penguin in Madagascar. He
worked on several DreamWorks films Shrek, Shrek 2, Shrek the Third and Shrek 4 - D. He started his filming career at Amblimation studios and worked on We're
Back! A Dinosaur's Story and Balto. When he joined DreamWorks he not only started his editing career but also his acting career. He worked on the Shrek series
as an associate editor and voice of the Three Blind Mice and Thelonious, Lord Farquad's Henchman. He worked many times with another English cameraman and voice
actor, Simon J. Smith.
</item 40>

<item 41>
Thanos
The character appears in various Marvel Cinematic Universe films, including The Avengers (2012), portrayed by Damion Poitier, and Guardians of the Galaxy
(2014), Avengers: Age of Ultron (2015), Avengers: Infinity War (2018), and its untitled sequel (2019), portrayed by Josh Brolin through voice and motion
capture. The character has appeared in various comic adaptations, including animated television series, arcade, and video games.
</item 41>

<item 42>
Stephen Trombley
Stephen Trombley (Born Star Lake, New York, 8 December 1954) is an American author, filmmaker and musician. He took British citizenship in 2003 and is a dual
national. He is president of the independent film and television production company Worldview Pictures.
</item 42>

<item 43>
Karl Urban
Karl - Heinz Urban (born 7 June 1972) is a New Zealand actor. He has played Julius Caesar and Cupid in Xena: Warrior Princess and Hercules: The Legendary
Journeys, Éomer in the second and third installments of Peter Jackson's The Lord of the Rings trilogy, Munder in Ghost Ship, Kirill in The Bourne Supremacy,
Black Hat in Priest, John Grimm in Doom, William Cooper in Red, Gavin in Pete's Dragon, Vincent in The Loft, Vaako in the second and third installments of the
Riddick film series, Dr. Leonard ``Bones ''McCoy in Star Trek, Star Trek Into Darkness and Star Trek Beyond, and Judge Dredd in Dredd. He won acclaim for his
performances in New Zealand films The Price of Milk and Out of the Blue. He also played the main character John Kennex in the short - lived television series
Almost Human. He plays Skurge in the 2017 Marvel Studios film Thor: Ragnarok.
</item 43>

<item 44>
Captain America: The Winter Soldier
Principal photography began on April 1, 2013, at the Raleigh Manhattan Beach Studios in Los Angeles, under the working title Freezer Burn. Scenes taking place
on the Lemurian Star were filmed on the Sea Launch Commander, docked in Long Beach, California. In early May, Dominic Cooper confirmed he would return as Howard
Stark. On May 14, 2013, production moved to Washington, D.C. with filming taking place at the National Mall and the Theodore Roosevelt Bridge. The following
day, Garry Shandling was spotted on set reprising his Iron Man 2 role of Senator Stern. Other filming locations in Washington, D.C. included the Willard Hotel
and Dupont Circle.
</item 44>

<item 45>
Dog with a Blog
Stan panicked and shouted Robert's name right in front of her, exposing his secret and making Grandma James faint. Stan is also very sensitive about being
called ``just a dog '', which Avery called him in the episode`` Stan Runs Away''. After a year of secretly writing a blog about his experiences with the family,
Avery, Chloe, and Tyler soon discover Stan's blog in ``The Kids Find Out Stan Blogs ''.
</item 45>

<item 46>
The SpongeBob Movie: Sponge Out of Water
Tom Kenny as the voice of SpongeBob SquarePants / The Invincibubble and Gary the Snail Clancy Brown as the voice of Mr. Krabs / Sir Pinch - a-Lot, SpongeBob and
Squidward's boss Rodger Bumpass as the voice of Squidward Tentacles / Sour Note, SpongeBob's coworker Bill Fagerbakke as the voice of Patrick Star / Mr.
Superawesomeness, SpongeBob's neighbor and best friend Mr. Lawrence as the voice of Plankton / Plank - Ton, Mr. Krabs' arch - rival and Karen's husband Jill
Talley as the voice of Karen, Plankton's sentient computer sidekick and wife Carolyn Lawrence as the voice of Sandy Cheeks / The Rodent, a squirrel from Texas
Mary Jo Catlett as the voice of Mrs. Puff, SpongeBob's boating school teacher Lori Alan as the voice of Pearl Krabs, a teenage whale who is Mr.
</item 46>

<item 47>
John Viener
John D. Viener (born July 10, 1972) is an American actor, voice actor, writer, and comedian. Viener was born in New York City, New York. He is a writer and
producer on the television series "Family Guy", where he also voices many miscellaneous characters.
</item 47>

<item 48>
John Kassir
He is also known for his various roles in season 1 of The Amanda Show. He voiced the Ice King in the original Adventure Time pilot but was replaced by Tom Kenny
for the series. He also provided additional voice over work for Sonic the Hedgehog, Eek! The Cat, The Brothers Flub, Dead Rising, Casper's Scare School, Spider
- Man 3, Curious George 2: Follow That Monkey!, Diablo III, Monsters University, The Prophet, Halo 5: Guardians and The Secret Life of Pets.
</item 48>

<item 49>
Hugo Weaving
Hugo Wallace Weaving (born 4 April 1960) is a British - Australian film and stage actor. He is best known for playing Agent Smith in The Matrix trilogy (1999 --
2003), Elrond in The Lord of the Rings (2001 -- 2003) and The Hobbit (2012 -- 2014) film trilogies, V in V for Vendetta (2006), Red Skull in Captain America:
The First Avenger (2011) and Tom Doss in Hacksaw Ridge (2016).
</item 49>

<item 50>
Steven Zirnkilton
Steven M. Zirnkilton (born Stephen Morgan Zirnkilton; August 18, 1958) is an American voice - over actor and former politician from Maine. Zirnkilton is known
for providing the opening narration of all US shows in the Law & Order franchise. He received the job after he was originally hired by series creator Dick Wolf
for a small part on Law & Order.
</item 50>

<item 51>
Bill Fagerbakke
William Mark Fagerbakke (/ ˈfeɪɡərbɑːki /; born October 4, 1957) is an American actor and voice actor. He is best known for his long - running roles as Patrick
Star in the animated series SpongeBob SquarePants and Michael ``Dauber ''Dybinski on the sitcom Coach. He also appeared in 12 episodes of the sitcom How I Met
Your Mother as Marshall Eriksen's father Marvin.
</item 51>

<item 52>
Ian Holm
Holm raised his profile in 1997 with two prominent roles, as the stressed but gentle priest Vito Cornelius in The Fifth Element and the tormented plaintiff's
lawyer in The Sweet Hereafter. In 2001 he starred in From Hell as the physician Sir William Withey Gull. The same year he appeared as Bilbo Baggins in the
blockbuster film The Lord of the Rings: The Fellowship of the Ring, having previously played Bilbo's nephew Frodo Baggins in a 1981 BBC Radio adaptation of The
Lord of the Rings. He reappeared in the trilogy in The Lord of the Rings: The Return of the King (2003), for which he shared a SAG award for Outstanding
Performance by a Cast in a Motion Picture. He reprised his role as the elder Bilbo Baggins in the movie The Hobbit: An Unexpected Journey and The Hobbit: The
Battle of the Five Armies.
</item 52>

<item 53>
The SpongeBob Movie: Sponge Out of Water
Tom Kenny as the voice of SpongeBob SquarePants / The Invincibubble and Gary the Snail Antonio Banderas as Burger Beard the Pirate Clancy Brown as the voice of
Mr. Krabs / Sir Pinch - a-Lot, SpongeBob and Squidward's boss Rodger Bumpass as the voice of Squidward Tentacles / Sour Note, SpongeBob's coworker Bill
Fagerbakke as the voice of Patrick Star / Mr. Superawesomeness, SpongeBob's neighbor and best friend Mr. Lawrence as the voice of Plankton / Plank - Ton, Mr.
Krabs' arch - rival and Karen's husband Jill Talley as the voice of Karen, Plankton's sentient computer sidekick and wife Carolyn Lawrence as the voice of Sandy
Cheeks / The Rodent, a squirrel from Texas Mary Jo Catlett as the voice of Mrs. Puff, SpongeBob's boating school teacher Lori Alan as the voice of Pearl Krabs,
a teenage whale who is Mr.
</item 53>

<item 54>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil
War (2016). He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's
film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the
World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 54>

<item 55>
John Kassir
John Kassir (born October 24, 1957) is an American actor and voice actor. He is known as the voice of the Crypt Keeper in HBO's Tales from the Crypt franchise.
Kassir is also known for his role as Ralph in the Off - Broadway show Reefer Madness, as well as its film adaptation, as well as his voice over work as Buster
Bunny (taking over for Charlie Adler late in the final season of Tiny Toon Adventures), Ray ``Raymundo ''Rocket on Rocket Power, the mischievous raccoon Meeko
in Pocahontas and its direct - to - video sequel, Jibolba in the Tak and the Power of Juju video game series, Pete Puma in The Looney Tunes Show, and Deadpool
in X-Men Legends II: Rise of Apocalypse and the Marvel: Ultimate Alliance series. He has also done the voice of Rizzo for the Spyro game, Skylanders: Spyro's
Adventure, and voiced Ghost Roaster in Skylanders: Giants, as well as Short Cut in Skylanders: Trap Team and Pit Boss in Skylanders: Imaginators.
</item 55>

<item 56>
Albert Brooks
Albert Lawrence Brooks (born Albert Lawrence Einstein; July 22, 1947) is an American actor, filmmaker, author, and comedian. He received an Academy Award
nomination for Best Supporting Actor for 1987's Broadcast News and was widely praised for his performance in the 2011 film Drive. His voice acting credits
include Marlin in Finding Nemo (2003) and Finding Dory (2016), and recurring guest voices for The Simpsons, including Russ Cargill in The Simpsons Movie (2007).
He has directed, written, and starred in several comedy films, such as Modern Romance (1981), Lost in America (1985), and Defending Your Life (1991). He is also
the author of 2030: The Real Story of What Happens to America (2011).
</item 56>

<item 57>
Wil Wheaton
Richard William Wheaton III (born July 29, 1972) is an American actor, blogger, voice actor and writer. He portrayed Wesley Crusher on the television series
Star Trek: The Next Generation, Gordie Lachance in the film Stand by Me, Joey Trotta in Toy Soldiers and Bennett Hoenicker in Flubber. Wheaton has also appeared
in recurring roles as Aqualad in Teen Titans, Cosmic Boy on the Legion of Super Heroes and Mike Morningstar / Darkstar in the Ben 10 universe. He has also
regularly appeared as a fictionalized version of himself on the CBS sitcom The Big Bang Theory and in the roles of Fawkes on The Guild, Colin Mason on Leverage
and Dr. Isaac Parrish on Eureka. Wheaton is also the host and co-creator of the YouTube board game show TableTop.
</item 57>

<item 58>
List of Family Guy cast members
Alex Borstein voices Lois Griffin, Asian correspondent Tricia Takanawa, Loretta Brown and Lois' mother Barbara Pewterschmidt. Borstein was asked to provide a
voice for the pilot while she was working on MADtv. She had not met MacFarlane or seen any of his artwork and said it was ``really sight unseen ''. At the time,
Borstein performed in a stage show in Los Angeles, in which she played a redhead mother whose voice she had based on one of her cousins. The voice was
originally slower (and deeper for the original series), but when MacFarlane heard it, he replied`` Make it a little less fucking annoying... and speed it up, or
every episode will last four hours.''
</item 58>

<item 59>
Treebeard
The Ents at the Entmoot decline Merry and Pippin's request for help. Treebeard is carrying the Hobbits through Fangorn Forest when Pippin gets an idea: he asks
Treebeard to carry them toward Isengard, because that is the ``last place ''Saruman would look for them. When Treebeard gets close to the forest's edge, he sees
the devastation wrought by Saruman's Orcs. The trees have all been hacked down to serve as fuel for Saruman's war machines. In anger, Treebeard summons the
other Ents, who emerge from the forest. They attack Isengard and flood it. Treebeard, in addition, sends the Huorns to attack Saruman's Orcs as they retreated
from Helm's Deep. In a deleted scene, Treebeard mentions to the hobbits about the Entwives and how they literally were lost. He also rescues them from a tree
that holds them captive (similar to a scene in the novel of The Fellowship of the Ring, with Tom Bombadil).
</item 59>

<item 60>
Treebeard
In Peter Jackson's films The Lord of the Rings: The Two Towers (2002) and The Lord of the Rings: The Return of the King (2003), Treebeard is a combination of a
large animatronic model and a CGI construct; his voice is performed by John Rhys - Davies, who also portrays Gimli. In The Two Towers, Merry and Pippin run into
the Fangorn Forest in an attempt to escape a band of Uruk - hai and orcs that kidnapped them. There, they are pursued by one orc. Treebeard awakens, crushes the
orc, and takes Merry and Pippin to the ``White Wizard ''(later revealed to be a revived Gandalf) to see if they were`` little orcs'' or not. Assured that they
are not orcs, Treebeard keeps the hobbits with him for safety. The Ents at the Entmoot decline Merry and Pippin's request for help.
</item 60>

<item 61>
Cleveland Brown
In the earlier seasons of Family Guy, Cleveland frequently appeared alongside his wife Loretta Brown (voiced by Alex Borstein), until their divorce was
portrayed in the Family Guy season 4 episode ``The Cleveland -- Loretta Quagmire ''. The pilot episode of The Cleveland Show depicts Cleveland's farewell to the
familiar characters and settings of Family Guy. The Cleveland Show establishes its setting of Stoolbend, Virginia as Cleveland's childhood home town, and
introduces a new family and set of characters supporting Cleveland as lead. Following The Cleveland Show's cancellation in 2013, Cleveland returned to Family
Guy.
</item 61>

<item 62>
Ant-Man (film)
Additionally, John Slattery and Hayley Atwell reprise their roles as Howard Stark and Peggy Carter, respectively, from previous MCU media. Slattery stated that
his involvement in Ant - Man was ``not that much more ''than his participation in Iron Man 2, while Atwell described her appearance as being`` more of a
cameo''. Abby Ryder Fortson portrays Cassie, the daughter of Lang and Maggie; Gregg Turkington appears as Dale, the manager of a Baskin - Robbins store; and
Martin Donovan plays Mitchell Carson, a former member of S.H.I.E.L.D. who works for Hydra and looks to purchase the Yellowjacket technology. YouTuber Anna Akana
portrays a writer in Luis' story at the end of the film. Garrett Morris, who portrayed Ant - Man in a Saturday Night Live sketch, appears as a taxi driver. Ant
- Man co-creator Stan Lee makes a cameo appearance in the film as a bartender. Chris Evans and Sebastian Stan make uncredited appearances during the
post-credits scene as Steve Rogers / Captain America and Bucky Barnes / Winter Soldier, respectively.
</item 62>

<item 63>
Peter Ostrum
Peter Gardner Ostrum (/ ˈoʊstrəm /; born November 1957) is an American veterinarian and former child actor whose only film role was as Charlie Bucket in the
1971 motion picture Willy Wonka & the Chocolate Factory.
</item 63>

<item 64>
Big Mouth (TV series)
Nick Kroll as: Nick Birch, an adolescent boy, with a mother named Diane who babies him and father named Elliot who overshares. He also has an older brother
named Judd and a sister named Leah. Maurice the Hormone Monster, a wild thing - type monster who follows Andrew around and is responsible for his brooding
sexual desires, which frequently occur at inappropriate moments. Coach Steve, the middle school gym class teacher, who is incompetent and overly talkative,
often trying to get his colleagues -- or even the students -- to hang out (often to no avail). It is heavily implied that the coach may be mentally disabled.
Kroll also voices Lola, Lady Liberty, a ladybug, Joe Walsh, the ghosts of Picasso and Richard Burton, and Sylvester Stallone.
</item 64>

<item 65>
Deep Roy
Deep Roy (born Mohinder Purba; 1 December 1957), sometimes credited as Roy Deep, is a Anglo - Indian actor, stuntman, puppeteer and comedian. Due to his
diminutive size (stated by IMDB to be 4'4 ''or 132 cm), he has appeared in a number of similar - sized roles, such as the Oompa - Loompas in Charlie and the
Chocolate Factory, Keenser in Star Trek and subsequent films (``Kelvin Timeline''), and in television series such as The X-Files, Doctor Who and Eastbound &
Down.
</item 65>

<item 66>
Roger Carel
Roger Carel (born Roger Bancharel; 14 August 1927) is a French actor and voice talent, known for his recurring film roles as Asterix, the French voice of "Star
Wars'" C-3PO, and the French voice of Winnie-the-Pooh, Piglet, and Rabbit in Winnie the Pooh. He is also dubbing David Suchet as Hercule Poirot in Agatha
Christie's Poirot. He also voiced Wally Gator, Mickey Mouse, Yogi Bear, Kermit the Frog, Heathcliff, Foghorn Leghorn, ALF and many other famous characters in
French. He was born in Paris, France.
</item 66>

<item 67>
The Santa Clause 3: The Escape Clause
The film stars Tim Allen returning as Scott Calvin / Santa Claus and Martin Short as Jack Frost. Allen and Short had previously worked together in the 1997
Disney comedy feature film, Jungle 2 Jungle. Most of the supporting actors from the first two films reprise their roles, with the exception of David Krumholtz,
who played Bernard the Arch - elf. As a result of his absence, Curtis (played by Spencer Breslin), who was previously the Assistant Head Elf, has now been
promoted to Bernard's former position. Like the previous film, this film was shot in the Canadian cities of Vancouver and Calgary. This was Peter Boyle's final
film to be released before he died from cancer one month after its release. (The 2008 film All Roads Lead Home would be released posthumously.)
</item 67>

<item 68>
Mr. Lawrence
Douglas Lawrence Osowski, credited as Mr. Lawrence and sometimes Doug Lawrence, is an American voice actor, writer, director, comedian, and storyboard artist.
He is known for his work as a writer and actor for the animated series Rocko's Modern Life and SpongeBob SquarePants.
</item 68>

<item 69>
Michael T. Scott
Michael T. Scott is an American comedy writer, animation director and creator of the Happy Fatties online cartoon series, which has been featured on several
notable web video sites including, YouTube, Dailymotion, Yahoo! Video, Openfilm, Animation World Network, Crackle, Aniboom, Funny or Die and Newgrounds.
</item 69>

<item 70>
List of SpongeBob SquarePants cast members
Actor Character (s) Tom Kenny SpongeBob SquarePants Gary the Snail French Narrator Hans Patchy the Pirate Harold SquarePants Dirty Bubble Grandpa SquarePants
Other miscellaneous characters Clancy Brown Mr. Krabs Other miscellaneous characters Rodger Bumpass Squidward Tentacles Other miscellaneous characters Bill
Fagerbakke Patrick Star Other miscellaneous characters Mr. Lawrence Plankton Potty the Parrot Realistic Fish Head Larry the Lobster Other miscellaneous
characters Jill Talley Karen Other miscellaneous characters Carolyn Lawrence Sandy Cheeks Other miscellaneous characters Mary Jo Catlett Mrs. Puff Other
miscellaneous characters Lori Alan Pearl Other miscellaneous characters
</item 70>

<item 71>
A Piñata Named Desire
"A Piñata Named Desire" is the eleventh episode of the sixth season of the animated comedy series "American Dad!". It first aired on Fox in the United States on
February 13, 2011. This episode mainly centers on Roger and Stan, who begin to experience tensions growing against each other for the dominant figure in the
house. Roger becomes tired of Stan's stance as the authoritarian figure of the house, and he challenges Stan's leadership qualities. Stan insists that he is
better at Roger at everything, and he tells him that he has a mission that involves acting. Unknown to Stan, Roger spies on him, only to find out that Stan is a
terrible actor. Roger later boasts to the house that he is a better actor than Stan, but he eventually teaches him to improve his acting skills. Meanwhile,
Steve and his friends plan to throw their last slumber party together.
</item 71>

<item 72>
Figwit
Bret McKenzie, half of the musical comedy duo Flight of the Conchords and a Wellington native, first landed a small role as an extra in The Lord of the Rings:
The Fellowship of the Ring. He appears sitting next to Aragorn during the council in Rivendell scene. When it is decided that the Ring must be destroyed, Frodo
offers to take the Ring to Mordor, and Elrond proclaims the formation of the Fellowship of the Ring. The elf was dubbed ``Figwit ''by Tolkien fan Iris Hadad;
after seeing Frodo agree to take the ring, saying`` I will take it'', the film switches to a shot where Figwit can be seen standing on the far right, and
Hadad's initial reaction was ``Frodo is grea... who is THAT?!? ''Later, Hadad corresponded with her university friend Sherry de Andres, and the two created the
first Figwit fan website, www.figwitlives.net, calling him`` Legolas for the thinking woman''.
</item 72>

<item 73>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 73>

<item 74>
Mikael Persbrandt
Mikael Åke Persbrandt (born 25 September 1963) is a Swedish actor. In Swedish films he is perhaps best known for playing Gunvald Larsson in the Beck series of
movies. He is internationally known for his starring role in the Academy Award winning feature, In a Better World, directed by Susanne Bier. His performance
earned him a 2011 European Film Award nomination for Best Actor. Other parts include the role of Carl Hamilton from the novels by Jan Guillou, as well as Beorn
in The Hobbit.
</item 74>

<item 75>
Freddie Stroma
Frederic Wilhelm C.J. Sjöström (born 8 January 1987), known professionally as Freddie Stroma, is a British actor and model, best known for playing Cormac
McLaggen in the Harry Potter film series and Luke in the 2011 musical comedy film A Cinderella Story: Once Upon a Song. He starred as Adam Cromwell on the
dramedy series Unreal, which premiered on Lifetime in June 2015. He starred as Brit Vayner in the 2016 Michael Bay war film, 13 Hours: The Secret Soldiers of
Benghazi. In 2016, he played H.G. Wells in the ABC series, Time After Time.
</item 75>

<item 76>
The Lord of the Rings (film series)
Tolkien Starring Elijah Wood Ian McKellen Liv Tyler Viggo Mortensen Sean Astin Cate Blanchett John Rhys - Davies Bernard Hill Billy Boyd Dominic Monaghan
Orlando Bloom Christopher Lee Hugo Weaving Miranda Otto David Wenham Brad Dourif Karl Urban John Noble Sean Bean Ian Holm Andy Serkis (See below) Music by
Howard Shore Cinematography Andrew Lesnie Edited by John Gilbert (The Fellowship of the Ring) Michael J. Horton Jabez Olssen (The Two Towers) Jamie Selkirk (The
Return of the King) Production company WingNut Films The Saul Zaentz Company Distributed by New Line Cinema Release date 19 December 2001 (2001 - 12 - 19) (The
Fellowship of the Ring) 18 December 2002 (2002 - 12 - 18) (The Two Towers) 17 December 2003 (2003 - 12 - 17) (The Return of the King) Running time 558 minutes
(theatrical edition length) Country New Zealand United States Language English Budget $281,000,000 Box office $2,917,506,956
</item 76>

<item 77>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' animated feature film The Lion King (1994) as the main antagonist. The character is voiced by
Jeremy Irons while his singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his
singing voice. Subsequently, Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in which he is voiced
entirely by Cummings, and has a non speaking role in The Lion King 11⁄2 as well as appearing in the Broadway musical adaptation of the film, in which the role
of Scar was originated by John Vickery.
</item 77>

<item 78>
Deep Roy
Deep Roy (born Mohinder Purba; 1 December 1957), sometimes credited as Roy Deep, is a Kenyan - English actor, stuntman, puppeteer and comedian. Due to his
diminutive size (stated by IMDB to be 4'4 ''or 132 cm), he has appeared in a number of similar - sized roles, such as the Oompa - Loompas in Charlie and the
Chocolate Factory, Keenser in Star Trek and subsequent films (``Kelvin Timeline''), and in television series such as The X-Files, Doctor Who and Eastbound &
Down.
</item 78>

<item 79>
Aragorn
2931 Death 1 March, F.A. 120 (age 210) Once Owned Andúril Ring of Barahir Sceptre of Annúminas Notable Aliases Elessar (Elfstone) Telcontar (``Strider '')
Thorongil (`` Eagle of the Star'') Estel (``Hope '') Family Spouse (s) Arwen Parentage Arathorn II and Gilraen; Elrond (foster father) Children Eldarion, at
least two daughters Other Notable Relations Isildur Anárion Elendil Elros Book Appearances The Fellowship of the Ring The Two Towers The Return of the King
Portrayed By Viggo Mortensen Major character in The Fellowship of the Ring The Two Towers The Return of the King Portrayals in adaptations The Lord of the
Rings: The Fellowship of the Ring (film) The Lord of the Rings: The Two Towers (film) The Lord of the Rings: The Return of the King (film)
</item 79>

<item 80>
Elijah Wood
Elijah Jordan Wood (born January 28, 1981) is an American actor, voice actor, DJ, and producer. He is best known for his high - profile leading role as Frodo
Baggins in Peter Jackson's epic film trilogy The Lord of the Rings (2001 -- 03).
</item 80>

<item 81>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' 32nd animated feature film The Lion King (1994). The character is voiced by Jeremy Irons
while his singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his singing voice.
Subsequently, Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in both of which he is voiced entirely by
Cummings, as well as appearing in the Broadway musical adaptation of the film, in which the role of Scar was originated by John Vickery.
</item 81>

<item 82>
Junior Stanislas
He started his career in the youth team of West Ham United at the age of 10 in 2000. He signed a three-year academy contract in the summer of 2006, playing
regularly for the under-18 side and reserves. In November 2008, he joined League One club Southend United on a six-week loan. He made his first-team debut for
West Ham in March 2009, at the age of 19. He signed a three-and-a-half-year contract in April 2009.
</item 82>

<item 83>
Michelle Magorian
Michelle Magorian was born in Portsmouth, Hampshire, and is of Armenian origin. She lived in Singapore and Australia from age seven to nine. As a child she
spent as much time as possible in the King's Theatre in Portsmouth and her ambition was to become an actress. After three years of study at the Rose Bruford
College of Speech and Drama, she spent two years at Marcel Marceau's L'école Internationale de Mime in Paris. From there she launched into a professional acting
career and spent a few years touring all over the country - from Scotland to Devon and then Yorkshire - working in repertory companies, taking any part she
could. Michelle's worst stage part was playing Orinoco in "The Wombles" musical. All this time she had been secretly writing stories. When she was 24 she became
interested in children's books, and decided to write one herself.
</item 83>

<item 84>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is best known for voicing the role of Lois Griffin on
the animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 84>

<item 85>
Richard Armitage (actor)
Richard Crispin Armitage (born 22 August 1971) is an English film, television, theatre and voice actor. He received notice in the UK with his first leading role
as John Thornton in the British television programme North & South (2004). But it was his role as dwarf prince and leader Thorin Oakenshield in Peter Jackson's
film trilogy adaptation of The Hobbit that first brought him international recognition. Other notable roles include John Proctor in Yaël Farber's stage
production of Arthur Miller's The Crucible, Francis Dolarhyde in the American TV series Hannibal, Lucas North in the British TV drama Spooks, John Porter in the
British TV drama Strike Back, and Guy of Gisborne in the British TV drama Robin Hood. He more recently voiced Trevor Belmont in the Netflix adaptation of
Castlevania.
</item 85>

<item 86>
Daniel Stern (actor)
Daniel Jacob Stern (born August 28, 1957) is an American film and television actor, director and screenwriter. He is known for his roles as Marv Merchants in
Home Alone, Home Alone 2: Lost in New York, and the voice of Adult Kevin Arnold on the television series The Wonder Years. He also starred in the horror comedy
film Otis.
</item 86>

<item 87>
List of The Cleveland Show characters
Cleveland Brown (voiced by Mike Henry) is the protagonist of the series. He is a heavy - set African - American male who is very polite to everyone and has a
unique laugh. He was formerly one of Peter Griffin's best friends in Family Guy and also owned and ran a deli. In ``Pilot ''he moves to the town of Stoolbend,
Virginia to show his son where he grew up (even though Cleveland was in love with Donna but they were only friends and she did not know it). Eventually
re-sparking his relationship with her, they get married and he and his son move in with her and her two children. Cleveland is usually depicted as exceedingly
gentle and patient, and it is only on rare occasions that he has been known to lose his temper and resort to violence. However, Cleveland gets visibly annoyed
with racist behavior, which sometimes is justified. He often acts as the voice of caution when other characters hatch harebrained schemes. Cleveland's speech is
slow and almost elongated in Family Guy, but in The Cleveland Show his voice has a wide variety. Various flashbacks give conflicting histories of his speech
patterns.
</item 87>

<item 88>
Dian Bachar
Dian Bachar (; born October 26, 1970 in Denver, Colorado) is an American actor most notable for his roles in various films by or starring his friends Trey
Parker and Matt Stone, such as "Cannibal! The Musical" (George Noon), "Orgazmo" (Ben Chapleski) and his most famous role as Kenny "Squeak" Scolari in 1998's
"BASEketball", as well as making the occasional appearance on "South Park". He appeared as an alien engineer in "Galaxy Quest". Although the bulk of his scenes
were cut, he can be seen on the DVD's "Special Features".
</item 88>

<item 89>
Hannah Banana
``Hannah Banana ''was written by series regular Cherry Chevapravatdumrong and directed by John Holmquist, before the conclusion of the eighth production season.
Commenting on the original development of the episode, series creator and executive producer Seth MacFarlane stated,`` (The episode) was the result of our
ongoing desire to let the series stagnate, and kind of evolve things that may have run their course. There's only so many times you can do the Evil Monkey
jumping out of that closet, before the joke gets old, and I think often times there's a fear to mess with what works, and change things permanently. (...) We
literally retired the Evil Monkey in this episode, and got a great episode out of it, which was worth it, and kind of evolved the series in a way.'' Singer and
actress Candace Marie provided the voice of Miley Cyrus. Marie received the role when her producer alerted her of the audition, and she eventually received a
call from the Family Guy casting director a month later. Even though the episode mocked Cyrus, Marie did not think she would upset any of Cyrus' fans.
</item 89>

<item 90>
Big Stan
Big Stan is a 2007 American prison comedy directed and produced by Rob Schneider, who also starred in the film. The film co-stars Jennifer Morrison, Scott
Wilson and David Carradine. The film also features Henry Gibson in his final role. Although released in some markets during the fall of 2008, it was released
straight to DVD in the U.S. on March 24, 2009. It debuted at number 17 on the DVD rental charts of March 23–30, 2009. On the radio show "Loveline", Schneider
stated that this film will be an "anti-man-raping" film — referring to prison rape.
</item 90>

<item 91>
List of Family Guy cast members
The recurring guest voices include Adam Carolla as Death, Patrick Stewart as Susie Swanson, Scott Grimes as Kevin Swanson and Sanaa Lathan as Donna Tubbs Brown.
Previous recurring guests included Phyllis Diller in three episodes as Peter's Mother, Thelma, and Charles Durning as Peter's father, Francis. Both characters
have since died, but Durning returned once to play Francis as a ghost. Early in the show's run, Fred Willard and Jane Lynch had a recurring role as a family of
nudists. James Woods as James Woods.
</item 91>

<item 92>
Tim Long
Tim Long (born June 14, 1969) is a comedy writer born in Brandon, Manitoba, Canada. Tim calls Exeter, Ontario, Canada his home town and has written for "The
Simpsons", "Politically Incorrect", "Spy Magazine" and the "Late Show with David Letterman". Currently credited as a consulting producer on "The Simpsons", Long
was - until Season 20 - credited as an executive producer. His work has also recently appeared in the New York Times and The New Yorker. He also wrote the
episode "Mr Roboto" for YTV's "Mr. Young".
</item 92>

<item 93>
Alf Clausen
Alf Heiberg Clausen (born March 28, 1941) is an American film and television composer. He is best known for his work scoring many episodes of "The Simpsons", of
which he had been the sole composer between 1990 and 2017. Clausen has scored or orchestrated music for more than 30 films and television shows, including
"Moonlighting", "The Naked Gun", "ALF" and "Ferris Bueller's Day Off". Clausen received an Honorary Doctorate of Music from the prestigious Berklee College of
Music in 1996.
</item 93>

<item 94>
List of South Park cast members
Trey Parker voices four of the main characters: Stan Marsh, Eric Cartman, Randy Marsh and Mr. Garrison. He also provides the voices of several recurring
characters, such as Clyde Donovan, Mr. Hankey, Mr. Mackey, Stephen Stotch, Jimmy Valmer, Timmy Burch, Tuong Lu Kim and Phillip.
</item 94>

<item 95>
Aidan Turner
Aidan Turner (born 19 June 1983) is an Irish actor. He is best known for his roles as Kíli in the three - part fantasy film The Hobbit and Ross Poldark in the
2015 BBC adaptation of The Poldark Novels by Winston Graham. Notable television roles include those of Dante Gabriel Rossetti in Desperate Romantics, Ruairí
McGowan in The Clinic, and John Mitchell in the supernatural drama series Being Human.
</item 95>

<item 96>
Steve Smith (American Dad!)
Steven Anita ``Steve ''Smith is a fictional character in the animated television series American Dad!, voiced by Scott Grimes. He is Stan and Francine Smith's
only son and Hayley's younger brother as well as the youngest of the series' six main characters.
</item 96>

<item 97>
Howard the Duck (film)
Howard the Duck is a 1986 American comic science fiction film directed by Willard Huyck and starring Lea Thompson, Jeffrey Jones, and Tim Robbins. Based on the
Marvel comic book of the same title, the film was produced by Gloria Katz and written by Huyck and Katz, with George Lucas as executive producer. The screenplay
was originally intended to be an animated film, but the film adaptation became live-action because of a contractual obligation. Although several TV adaptations
of Marvel characters had aired during the preceding 21 years, this was the first theatrically released feature film, coming after the serial Captain America.
</item 97>

<item 98>
Andy Serkis
In 2015, Serkis began playing Ulysses Klaue in the Marvel Cinematic Universe, beginning with Avengers: Age of Ultron, which will be followed by Black Panther
(2018). Serkis has his own production company and motion capture workshop, The Imaginarium Studios in London, which he used for Jungle Book. He made his
directorial debut with Imaginarium's 2017 film Breathe.
</item 98>

<item 99>
Patrick Stewart
In the 1980s, Stewart began working in American television and film, with roles such as Captain Jean - Luc Picard in Star Trek: The Next Generation and its
successor films, as Professor Charles Xavier in the X-Men series of superhero movies, the lead of the Starz TV series Blunt Talk, and voice roles such as CIA
Deputy Director Avery Bullock in American Dad! and the poo emoji in The Emoji Movie. Having remained with the Royal Shakespeare Company, in 2008 Stewart played
King Claudius in Hamlet on the West End and won a second Olivier Award.
</item 99>

<item 100>
Manu Bennett
Jonathan Manu Bennett (born 10 October 1969) is a New Zealand - Australian actor. He is primarily known for portraying characters in epic fantasy works, such as
Crixus in the TV series Spartacus, Allanon in The Shannara Chronicles, Slade Wilson / Deathstroke in Arrow, and Azog the Defiler in the Hobbit film trilogy.
</item 100>
=== END ITEM id=0c3ca862ec85ab17 ===
