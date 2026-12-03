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

=== ITEM id=7a479e8b71c6af98 ===
Gold sentences and facts:
Sentence 0: Al gran sole carico d'amore ("In the Bright Sunshine Heavy with Love") is an opera (designated as an 'azione scenica') with music by Luigi Nono, based mainly on plays by Bertolt Brecht, but also incorporating texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin. Nono himself and Yuri Lyubimov wrote the libretto. It premiered at the Teatro alla Scala on 4 April 1975, conducted by Claudio Abbado. Lyubimov directed the original production. The UK premiere was at the 32nd Edinburgh Festival in 1978. In addition to vocal soloists, chorus and orchestra, the work incorporates taped sounds. This work is a product of Nono's strong political activism through the mid-1970s.
  Fact 0.0: Al gran sole carico d'amore ('In the Bright Sunshine Heavy with Love') is an opera designated as an 'azione scenica'.
  Fact 0.1: Al gran sole carico d'amore has music by Luigi Nono.
  Fact 0.2: Al gran sole carico d'amore is based mainly on plays by Bertolt Brecht.
  Fact 0.3: Al gran sole carico d'amore also incorporates texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin.
  Fact 0.4: Luigi Nono himself wrote the libretto of Al gran sole carico d'amore.
  Fact 0.5: Yuri Lyubimov wrote the libretto of Al gran sole carico d'amore.
  Fact 0.6: Al gran sole carico d'amore premiered at the Teatro alla Scala on 4 April 1975.
  Fact 0.7: Claudio Abbado conducted the premiere of Al gran sole carico d'amore.
  Fact 0.8: Yuri Lyubimov directed the original production of Al gran sole carico d'amore.
  Fact 0.9: The UK premiere of Al gran sole carico d'amore was at the 32nd Edinburgh Festival in 1978.
  Fact 0.10: Al gran sole carico d'amore includes vocal soloists, chorus and orchestra.
  Fact 0.11: Al gran sole carico d'amore incorporates taped sounds.
  Fact 0.12: Al gran sole carico d'amore is a product of Luigi Nono's strong political activism through the mid-1970s.
Sentence 1: He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love Letter", "Una fuga nel 1700"; and "The Dockside of San Marco". He sent to Paris in 1877-1878, the paintings: "Pigeons of St Mark", "El-Mazrama" (Mouchoir of the Sultan), "Los Saltimbanques", and "A venetian - A Daughter of the People".
  Fact 1.0: The painter studied under Giacomo Favretto.
  Fact 1.1: The painter studied under Alessandro Milesi.
  Fact 1.2: The painter studied under Luigi Nono.
  Fact 1.3: The painter studied at the Academy of Fine Arts in his native Venice.
  Fact 1.4: In 1873, the painter exhibited 'Né sposo né figlio' in Venice.
  Fact 1.5: In 1873, the painter exhibited 'Scena famigliare' in Venice.
  Fact 1.6: In 1877 at Paris, the painter exhibited 'Les saltimbanques'.
  Fact 1.7: In 1877 at Paris, the painter exhibited 'Les pingeons de Saint Marc'.
  Fact 1.8: The painter was active as a painter in Venice.
  Fact 1.9: Among the painter's watercolors is 'Le rondini', exhibited in 1880 at Turin.
  Fact 1.10: Among the painter's watercolors is 'Una calle', exhibited at the 1891 Mostra Triennale of the Brera Academy.
  Fact 1.11: In 1881 at Milan, the painter displayed 'Mercante di ventagli'.
  Fact 1.12: In 1881 at Milan, the painter displayed 'At the Predica'.
  Fact 1.13: In 1881 at Milan, the painter displayed 'Half-figure of a Girl'.
  Fact 1.14: In 1881 at Milan, the painter displayed 'Popolana'.
  Fact 1.15: In 1883 in Rome, the painter exhibited 'The Lovers'.
  Fact 1.16: The painter painted 'Love Letter'.
  Fact 1.17: The painter painted 'Una fuga nel 1700'.
  Fact 1.18: The painter painted 'The Dockside of San Marco'.
  Fact 1.19: The painter sent to Paris in 1877-1878 the painting 'Pigeons of St Mark'.
  Fact 1.20: The painter sent to Paris in 1877-1878 the painting 'El-Mazrama' (Mouchoir of the Sultan).
  Fact 1.21: The painter sent to Paris in 1877-1878 the painting 'Los Saltimbanques'.
  Fact 1.22: The painter sent to Paris in 1877-1878 the painting 'A venetian - A Daughter of the People'.
Sentence 2: Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha Jessica Gomes as Nola
  Fact 2.0: Bruce Willis plays Steve Ford, a Los Angeles private detective whose dog is stolen by a gang.
  Fact 2.1: Jason Momoa plays Spyder, a drug lord who forces Steve to do some jobs for the safety of his dog.
  Fact 2.2: John Goodman plays Dave Phillips, Steve's best friend.
  Fact 2.3: Thomas Middleditch plays John, an assistant in an operation to Steve.
  Fact 2.4: Famke Janssen plays Katey Ford, Steve's sister-in-law.
  Fact 2.5: Adam Goldberg plays Lou the Jew, a real estate developer.
  Fact 2.6: Elisabeth Röhm plays Anne Phillips, Dave's ex.
  Fact 2.7: Stephanie Sigman plays Lupe, Spyder's girlfriend.
  Fact 2.8: Wood Harris plays Prince.
  Fact 2.9: Christopher McDonald plays Mr. Carter.
  Fact 2.10: Adrian Martinez plays Tino, the owner of a local pizza store who wants to help Steve.
  Fact 2.11: Kal Penn plays Rajeesh, a grocery store clerk.
  Fact 2.12: Ken Davitian plays Yuri.
  Fact 2.13: Victor Ortiz plays Chewy.
  Fact 2.14: Emily Robinson plays Taylor.
  Fact 2.15: Ralph Garman plays Bum.
  Fact 2.16: Ron Funches plays Mocha.
  Fact 2.17: Jessica Gomes plays Nola.

Retrieved items:
<item 1>
Dominic Toretto
In The Fate of the Furious, Dom has betrayed his family and friends at the behest of a mysterious, seductive woman known as Cipher. After betraying his team to
steal an EMP device they were assigned to recover, it is revealed that Cipher -- the true mastermind behind both the attempted creation of the Nightshade device
in Fast & Furious 6 and also the near - theft of the God's Eye hacking device in Furious 7 -- has captured Elena and Dom's previously - unknown son, using them
as blackmail tools to ensure Dom's cooperation. Despite Cipher's dismissal of Dom's views on family and her access to multiple surveillance systems, Dom manages
to use his contacts to pass on a message to Magdalene Shaw, the mother of Deckard and Owen Shaw, allowing her to retrieve her sons and send them aboard Cipher's
plane via a tracking device slipped into Dom's necklace. Once the Shaws retrieve his son -- as Elena having been killed earlier for Cipher to make a point to
Dom -- Dom rejoins his team and destroys a Russian nuclear submarine Cipher was attempting to steal. Although Cipher escapes, Dom vows to protect his new son,
naming the boy Brian after his brother - in - law and best friend.
</item 1>

<item 2>
Emilie de Ravin
Emilie de Ravin (/ ˈɛməli də ˈrævɪn /; born 27 December 1981) is an Australian actress. She starred as Tess Harding on Roswell, Claire Littleton on the ABC
drama Lost, and as Belle on the ABC drama Once Upon a Time.
</item 2>

<item 3>
List of Pirates of the Caribbean characters
Carina Smyth, is portrayed by Kaya Scodelario in Dead Men Tell No Tales. Left at an orphanage as a child, she uses the diary her father left her to search for
the Trident of Poseidon. She is interested in the sciences, particularly astronomy.
</item 3>

<item 4>
James Remar
William James Remar (born December 31, 1953), is an American actor and voice actor. He played Richard, the on - off tycoon boyfriend of Kim Cattrall's character
in Sex and the City, Ajax in The Warriors (1979), homicidal maniac Albert Ganz in the thriller 48 Hrs. (1982), gangster Dutch Schultz in The Cotton Club (1984),
Lord Raiden in Mortal Kombat: Annihilation (1997), Giuseppe Salvatore in The CW TV series The Vampire Diaries, Jack Duff in Miracle on 34th Street (1994), and
Harry Morgan in the Showtime TV series Dexter. Since 2009, he has done voiceover work in ads for Lexus luxury cars. James Remar also studied acting at The
Neighborhood Playhouse School of the Theatre in New York City.
</item 4>

<item 5>
Oz the Great and Powerful
Oz the Great and Powerful is a 2013 American fantasy adventure film directed by Sam Raimi and produced by Joe Roth, from a screenplay written by David Lindsay -
Abaire and Mitchell Kapner. The film stars James Franco, Michelle Williams, Rachel Weisz and Mila Kunis, with Zach Braff, Bill Cobbs, Joey King, and Tony Cox in
supporting roles. Based on L. Frank Baum's Oz novels and set 20 years before the events of the original novel, Oz the Great and Powerful is a spiritual prequel
to the 1939 Metro - Goldwyn - Mayer film, The Wizard of Oz. The film tells the story of Oscar Diggs, a deceptive magician who arrives in the Land of Oz and
encounters three witches: Theodora, Evanora, and Glinda. Oscar is then enlisted to restore order in Oz, while struggling to resolve conflicts with the witches
and himself.
</item 5>

<item 6>
Jaime Murray
Jaime Murray (born 21 July 1976) is an English actress, known for playing Stacie Monroe in the BBC series Hustle and Lila West in the Showtime series Dexter.
She is also known for her recurring roles as Gaia in the Starz miniseries Spartacus: Gods of the Arena, as Olivia Charles in The CW series Ringer, as Helena G.
Wells in the Syfy series Warehouse 13, as Stahma Tarr in the Syfy series Defiance, and as the Black Fairy in Once Upon a Time.
</item 6>

<item 7>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 7>

<item 8>
The Spy Who Dumped Me
The Spy Who Dumped Me Theatrical release poster Directed by Susanna Fogel Produced by Brian Grazer Erica Huggins Written by Susanna Fogel David Iserson Starring
Mila Kunis Kate McKinnon Justin Theroux Sam Heughan Gillian Anderson Music by Tyler Bates Cinematography Barry Peterson Edited by Johnathan Schwartz Production
company Imagine Entertainment Lionsgate Bron Studios Distributed by Lionsgate Release date August 3, 2018 (2018 - 08 - 03) (United States) Running time 117
minutes Country United States Language English Budget $40 million Box office $72 million
</item 8>

<item 9>
Snow White and the Huntsman
Kristen Stewart as Snow White Raffey Cassidy as young Snow White Chris Hemsworth as Eric the Huntsman Charlize Theron as Queen Ravenna, Snow White's evil
stepmother Izzy Meikle - Small as young Ravenna Sam Claflin as William, son of Duke Hammond Xavier Atkins as young William Sam Spruell as Finn, Ravenna's
brother and enforcer Elliot Reeve as young Finn Vincent Regan as Duke Hammond, William's father Lily Cole as Greta, a young girl who befriends Snow White Noah
Huntley as King Magnus, Snow White's father Liberty Ross as Queen Eleanor, Snow White's mother Chris Obi as the voice of Mirror Man, the physical form of the
Magic Mirror Rachael Stirling as Anna Hattie Gotobed as Lily Greg Hicks as Black Knight General Peter Ferdinando as Black Knight Anastasia Hille as Ravenna's
Mother
</item 9>

<item 10>
Ella Spira
Ella Spira is a composer based in London, United Kingdom. Spira co-founded the Production Company 'Sisters Grimm', alongside former Royal Ballet ballerina
Pietra Mello-Pittman. Spira writes and composes music for ballet and film, and also works as an arranger making dance remixes for popular UK artists. She was
born in Gloucester, and was mentored by film composer David Arnold.
</item 10>

<item 11>
Manu Bennett
Jonathan Manu Bennett (born 10 October 1969) is a New Zealand - Australian actor. He is primarily known for portraying characters in epic fantasy works, such as
Crixus in the TV series Spartacus, Allanon in The Shannara Chronicles, Slade Wilson / Deathstroke in Arrow, and Azog the Defiler in the Hobbit film trilogy.
</item 11>

<item 12>
Secretly, Greatly
Secretly, Greatly () is a 2013 South Korean action comedy-drama film starring Kim Soo-hyun, Park Ki-woong, and Lee Hyun-woo, who play North Korean spies who
infiltrate South Korea as a village idiot, a rock musician, and a high school student, respectively. They assimilate to small town life while awaiting their
orders, until one day, due to a sudden power shift in the North, their mission turns out to be an order to commit suicide.
</item 12>

<item 13>
List of Once Upon a Time characters
As the season progresses, Rumple's quest to reunite with her seems hopeless, until the series finale ``Leaving Storybrooke '', in which he sacrifices his heart
to save the Captain Hook from the Wish Realm. Upon his death, Belle appears to him on Mount Olympus in her signature golden dress. The two embrace and dance
together.
</item 13>

<item 14>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 14>

<item 15>
Lily (Once Upon a Time)
When Emma Swan discovers that a former friend from her past, Lily, is Maleficent's long lost daughter, she embarks on a quest to find her and bring her back to
Storybrooke in order to reunite her with Maleficent, and Regina teams up with her in an effort to warn Robin Hood about Zelena, but the two are about to face
what awaits them outside Storybrooke. Inside Storybrooke, Gold finds himself dealing with Belle, and back in Emma's past, her friendship with Lily after she is
placed in a foster home could threaten their future.
</item 15>

<item 16>
Liam Garrigan
Liam Thomas Garrigan (born 17 October 1981) is an English theatre and television actor. As a youth he attended classes at Kingston upon Hull's Northern Stage
Company and was a student at Wyke College, Kingston upon Hull. His first television role was as Nic Yorke in the BBC continuing drama series Holby City. He is
best known for his roles as Ian Al - Harazi on the Fox series 24: Live Another Day and King Arthur in the ABC series Once Upon a Time and Transformers: The Last
Knight.
</item 16>

<item 17>
Adriana Caselotti
Adriana Caselotti Caselotti in 1937 (1916 - 05 - 06) May 6, 1916 Bridgeport, Connecticut, U.S. January 18, 1997 (1997 - 01 - 18) (aged 80) Los Angeles,
California, U.S. Cause of death Respiratory failure from lung cancer Resting place Ashes scattered at Newport Beach, California Nationality American Occupation
Actress, voice actress, singer Years active 1932 -- 1997 Notable work Original voice of Princess Snow White in Disney's Snow White and the Seven Dwarfs (1937)
Spouse (s) Robert Chard (m. 1945 --?; divorced) Norval Mitchell (m. 1952; his death 1972) Dr. Joseph Dana Costigan (m. 1972; his death 1982) Florian St. Pierre
(m. 1989 --?; divorced) Parent (s) Guido Caselotti (father) Maria Orefice (mother) Relatives Louise Caselotti (older sister) Awards Disney Legend (1994)
</item 17>

<item 18>
Silent Sonata
Silent Sonata () is a 2011 Slovenian drama film directed by Janez Burger and has no dialogue. The main producers are the Slovene Stara Gara and the Irish
Fastnet Films. "Silent Sonata" is the first official Slovene-Irish-Swedish-Finnish co-production and was shot in 35 days in Slovenia and Ireland. The world
premiere took place on the International Film Festival Rotterdam in 2011. The production crew included members from at least 18 countries. The film's original
title was "Circus Fantasticus", but only in Slovenia, as it is distributed under its original title.
</item 18>

<item 19>
The Fate of the Furious
Tego Calderón and Don Omar reprise their roles from previous films as Tego Leo and Rico Santos, former members of Dom's team from the Dominican Republic and Rio
de Janeiro, respectively. Luke Evans reprises his role from Fast & Furious 6 (2013) as Owen Shaw, Deckard's younger brother and a former Special Air Service
(SAS) soldier who formerly opposed Dom's team in Europe, and who helps his brother in rescuing Dom's son. Kristofer Hivju appears as Connor Rhodes, Cipher's
enforcer and right - hand man. Helen Mirren makes an uncredited cameo appearance as Magdalene Shaw, the mother of Deckard and Owen Shaw.
</item 19>

<item 20>
Last Day of Summer
Last Day of Summer is a 2009 drama-comedy film written, produced and directed by Vlad Yudin of The Vladar Company, featuring DJ Qualls, Nikki Reed, and William
Sadler.
</item 20>

<item 21>
David Copperfield (illusionist)
Copperfield also played the character The Magician in the 1980s horror film Terror Train and had an uncredited appearance in the 1994 film Prêt - à - Porter.
Most of his media appearances have been through television specials and guest spots on television programs. His illusions have included the disappearance of a
Learjet (1981), the vanishing and reappearance of the Statue of Liberty (1983), levitating over the Grand Canyon (1984), walking through the Great Wall of China
(1986), escaping from Alcatraz prison (1987), the disappearance of an Orient Express dining car (1991) and flying on stage for several minutes (1992).
</item 21>

<item 22>
Zach McGowan
Zachary Brendan McGowan (born May 5, 1980) is an American film and television actor and voice - over artist. He is known for his roles in television series
Shameless as Jody, Agents of S.H.I.E.L.D. as Anton Ivanov / The Superior, Black Sails as Charles Vane, and The 100 as Roan. Other highlights include parts in
the films Terminator Salvation, The Hunt for Eagle One, and the sequel The Hunt for Eagle One: Crash Point. He guest - starred in the television series Numbers,
CSI: Miami, and Cold Case, with voice - over work for the Scream Awards, Animal Planet and the video games Tom Clancy's Ghost Recon: Future Soldier, Resident
Evil: Operation Raccoon City, and Iron Man.
</item 22>

<item 23>
Howl's Moving Castle (film)
Character Japanese English (Disney Release) Sophie (Sofî) (young) Chieko Baisho Emily Mortimer Sophie (old) Jean Simmons Howl (Hauru) Takuya Kimura Christian
Bale Witch of the Waste (Arechi No Majo) Akihiro Miwa Lauren Bacall Calcifer (Karushifā) Tatsuya Gashūin Billy Crystal Markl (Marukuru) Ryūnosuke Kamiki Josh
Hutcherson Madame Suliman (Sariman) Haruko Kato Blythe Danner Lettie Yayoi Kazuki Jena Malone Honey Mayuno Yasokawa Mari Devon Prince Justin / Turnip Head
(Kakashi No Kabu) Yō Ōizumi Crispin Freeman Madge Rio Kanno Liliana Mumy King of Ingary (Kokuō) Akio Ōtsuka Mark Silverman Hin Daijirō Harada
</item 23>

<item 24>
San Andreas (film)
On May 28, Will Yun Lee joined the cast to play Dr. Kim Park, the co-director of the Caltech Seismology Lab in the film. On June 11, Australian singer and
actress Kylie Minogue joined the film to play Gruffudd's sister.
</item 24>

<item 25>
Broken (Once Upon a Time)
``Broken ''was co-written by co-creators Edward Kitsis and Adam Horowitz, while being directed by V veteran Ralph Hemecker. With the curse broken in the first
season finale, the writers felt that they could now go farther with each of the characters. In an attempt to instill a`` whole different vibe'' into the series,
they envisioned a larger ambition than the previous season. Horowitz explained, ``We have been allowed to do more at the start of the (season). Without
addressing the budget, everybody at the studio is on board with this as a big - canvas show... A lot of it actually is the learning - curve aspect of season 1,
where we figured out what we can do and how to do it well. We learned how to maximize our bang for our buck. The biggest key is time. If we can figure out our
stories far enough in advance, the more time our effects team and department heads will have. ''
</item 25>

<item 26>
Path of Hope
Path of Hope () is a 1950 Italian language drama film directed by Pietro Germi that belongs to the Italian neorealism film movement. It is based on Nino Di
Maria's novel "Cuori negli abissi". Federico Fellini co-wrote the script.
</item 26>

<item 27>
Once Upon a Time in Wonderland
Once Upon a Time in Wonderland is an American fantasy - drama series that aired on ABC from October 10, 2013 to April 3, 2014. It was created by Edward Kitsis,
Adam Horowitz, Zack Estrin, and Jane Espenson for ABC Studios. The program is a spin - off of the prior ABC series Once Upon a Time and aired on ABC at 8: 00 pm
Eastern / 7: 00 pm Central on Thursday nights in the 2013 -- 14 television season beginning October 10, 2013.
</item 27>

<item 28>
Jaime Murray
Jaime Murray (born 21 July 1976) is an English actress, known for playing Stacie Monroe in the BBC series Hustle (2004 -- 2012), Lila West in the Showtime
series Dexter (2007), Gaia in the Starz miniseries Spartacus: Gods of the Arena (2011), Olivia Charles in The CW series Ringer (2011 -- 2012), Helena G. Wells
in the Syfy series Warehouse 13 (2010 -- 2014), Stahma Tarr in the Syfy series Defiance (2013 -- 2015), Fiona / the Black Fairy in the ABC series Once Upon a
Time (2016 -- 2017) and Antoinette in the CW series The Originals (2018).
</item 28>

<item 29>
Jesse Stone: Lost in Paradise
Tom Selleck as Jesse Stone Mackenzie Foy as Jenny Luke Perry as Richard, the ``Boston Ripper ''Leslie Hope as Lt. Sydney Greenstreet William Devane as Dr. Dix
William Sadler as Gino Fish Amelia Rose Blaire as Charlotte / Amelia Hope Gloria Reuben as Thelma Gleffey Al Sapienza as Bruce Davies Tara Yelland as Mavis
Davies Alex Carter as Detective Dan Leary Christine Tizzard as Amanda Kohl Sudduth as Luther`` Suitcase'' Simpson Kerri Smith as Sister Mary John Ned the Dog as
Steve
</item 29>

<item 30>
Linda Cardellini
Linda Edna Cardellini / kɑːrdɛlɪni / kar - DEL - i - NEE (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and
Geeks, Samantha Taggart on ER, Velma Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series
Mad Men, Meg Rayburn on the Netflix original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for
voicing roles in animated projects such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity
Falls, and Megan in Sanjay and Craig.
</item 30>

<item 31>
Al Viola
Alfred Viola (June 16, 1919 – February 21, 2007) was an American jazz guitarist who worked with Frank Sinatra for 25 years and also played the mandolin on the
soundtrack of the film "The Godfather."
</item 31>

<item 32>
The Bodyguard (1992 film)
Frank, Rachel, Rachel's driver Henry (Christopher Birt), Rachel's son Fletcher (DeVaughn Nixon), and her sister Nicki (Michele Lamar Richards) then travel to a
large lakefront cabin in the mountains, the home of Frank's father, Herb (Ralph Waite). The next day, Fletcher is almost killed when a bomb explodes inside the
boat he rode moments before. After finding footprints around the cabin and sabotaged automobiles, Frank realizes that Rachel's stalker has followed them. After
securing the house for the night, Frank learns that Rachel's obsessive stalker and the person trying to kill her are not the same person. Angry and drunk, Nicki
admits that during a drug - induced fit of jealousy she hired a hitman to kill Rachel, but that the letters from the stalker came before that. However, she can
not call it off because she does not know the killer's identity.
</item 32>

<item 33>
Emilie de Ravin
Emilie de Ravin (/ ˈɛməli də ˈrævɪn /; born 27 December 1981) is an Australian actress. She starred as Tess Harding on Roswell (2000 -- 2002), Claire Littleton
on the ABC drama Lost (2004 -- 2010), and as Belle on the ABC drama Once Upon a Time (2012 -- 2017, 2018).
</item 33>

<item 34>
Al gran sole carico d'amore
Al gran sole carico d'amore ("In the Bright Sunshine Heavy with Love") is an opera (designated as an 'azione scenica') with music by Luigi Nono, based mainly on
plays by Bertolt Brecht, but also incorporating texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin. Nono himself and Yuri Lyubimov wrote the
libretto. It premiered at the Teatro alla Scala on 4 April 1975, conducted by Claudio Abbado. Lyubimov directed the original production. The UK premiere was at
the 32nd Edinburgh Festival in 1978. In addition to vocal soloists, chorus and orchestra, the work incorporates taped sounds. This work is a product of Nono's
strong political activism through the mid-1970s.
</item 34>

<item 35>
The Saint in New York (film)
The Saint in New York is an American 1938 crime film, directed by Ben Holmes and adapted from Leslie Charteris's novel of the same name by Charles Kaufman and
Mortimer Offner. After a police lieutenant is killed, the New York Police Department enlists gentleman criminal Simon Templar to fight criminal elements in the
city.
</item 35>

<item 36>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil
War (2016). He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's
film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the
World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 36>

<item 37>
Patrick Bergin
Patrick Connolly Bergin (born 4 February 1951) is an Irish actor perhaps best known for his leading role opposite Julia Roberts in Sleeping with the Enemy
(1991) and for playing the villainous Aidan Maguire in the BBC soap EastEnders (2017 -- present).
</item 37>

<item 38>
Freddie Stroma
Frederic Wilhelm C.J. Sjöström (born 8 January 1987), known professionally as Freddie Stroma, is a British actor and model, best known for playing Cormac
McLaggen in the Harry Potter film series and Luke in the 2011 musical comedy film A Cinderella Story: Once Upon a Song. He starred as Adam Cromwell on the
dramedy series Unreal, which premiered on Lifetime in June 2015. He starred as Brit Vayner in the 2016 Michael Bay war film, 13 Hours: The Secret Soldiers of
Benghazi. In 2016, he played H.G. Wells in the ABC series, Time After Time.
</item 38>

<item 39>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 39>

<item 40>
The Spy Who Dumped Me
The Spy Who Dumped Me is a 2018 American action comedy film directed by Susanna Fogel and co-written by Fogel and David Iserson. The film stars Mila Kunis, Kate
McKinnon, Justin Theroux, Sam Heughan, Hasan Minhaj and Gillian Anderson and follows two best friends who are chased through Europe by assassins after one of
their ex-boyfriends turns out to be a CIA agent. The film was released in the United States on August 3, 2018, by Lionsgate. It has grossed over $72 million and
received mixed reviews from critics, who questioned the film's intended genre and tone but praised the performances.
</item 40>

<item 41>
Every Secret Thing (film)
Every Secret Thing is a 2014 American crime film directed by Amy J. Berg and written by Nicole Holofcener, based on a 2004 novel of the same name written by
Laura Lippman. The film stars Diane Lane, Elizabeth Banks, Dakota Fanning, Danielle Macdonald, and Nate Parker, and is notable for being Academy Award-winning
actress Frances McDormand's debut as producer. The film was released theatrically on May 15, 2015 and on home video on August 4, 2015.
</item 41>

<item 42>
Waiting for the Messiah
Waiting for the Messiah () is a 2000 Argentine, Spanish, and Italian comedy drama film directed by Daniel Burman. The film features Daniel Hendler, Enrique
Piñeyro, Héctor Alterio, Melina Petriella, Stefania Sandrelli, Imanol Arias and Dolores Fonzi, among others.
</item 42>

<item 43>
Juliet of the Spirits
Juliet of the Spirits () is a 1965 Italian-French fantasy comedy-drama film directed by Federico Fellini and starring Giulietta Masina, Sandra Milo, Mario Pisu,
Valentina Cortese, and Valeska Gert. The film is about the visions, memories, and mysticism of a middle-aged woman that help her find the strength to leave her
philandering husband. The film uses "caricatural types and dream situations to represent a psychic landscape." It was Fellini's first feature-length color film,
but followed his use of color in "The Temptation of Doctor Antonio" episode in the portmanteau film "Boccaccio '70" (1962). "Juliet of the Spirits" won a Golden
Globe Award for Best Foreign Language Film in 1966.
</item 43>

<item 44>
Howl's Moving Castle (film)
Character Japanese English (Disney Release) Sophie (Sofî) (young) Chieko Baisho Emily Mortimer Sophie (old) Jean Simmons Howl (Hauru) Takuya Kimura Christian
Bale Witch of the Waste (Arechi No Majo) Akihiro Miwa Lauren Bacall Calcifer (Karushifā) Tatsuya Gashūin Billy Crystal Markl (Marukuru) Ryūnosuke Kamiki Josh
Hutcherson Madame Suliman (Sariman) Haruko Kato Blythe Danner Lettie Yayoi Kazuki Jena Malone Honey Mayuno Yasokawa Mari Devon Prince Justin / Turnip Head
(Kakashi No Kabu) Yō Ōizumi Crispin Freeman Madge Rio Kanno Liliana Mumy King of Ingary (Kokuō) Akio Ōtsuka Mark Silverman Hin Daijirō Harada Frank Welker
</item 44>

<item 45>
After Hours (film)
After Hours is a 1985 American black comedy film directed by Martin Scorsese, written by Joseph Minion, and starring Griffin Dunne with an ensemble cast. The
film follows Paul Hackett, portrayed by Dunne, as he experiences a series of misadventures while making his way home from New York City's SoHo district during
the night.
</item 45>

<item 46>
Secret of the Wings
Mae Whitman as Tinker Bell, a tinker fairy and Periwinkle's twin sister. Lucy Hale as Periwinkle, a frost fairy and Tinker Bell's twin sister. Timothy Dalton as
Lord Milori, the lord of the Winter Woods and Queen Clarion's love interest. Jeff Bennett as Dewey, a frost fairy. Lucy Liu as Silvermist, a water fairy. Raven
- Symone as Iridessa, a light fairy. Megan Hilty as Rosetta, a garden fairy. Pamela Adlon as Vidia, a fast - flying fairy. Angela Bartys as Fawn, an animal
fairy. Matt Lanter as Sled, a frost fairy and Rosetta's love interest. Debby Ryan as Spike, a frost fairy and Periwinkle's best friend. Grey DeLisle as Gliss, a
frost fairy and Periwinkle's secondary best friend. Rob Paulsen as Bobble, a wispy tinker fairy with large glasses and Clank's best friend. Jeff Bennett as
Clank, a large tinker fairy.
</item 46>

<item 47>
Ant-Man (film)
Additionally, John Slattery and Hayley Atwell reprise their roles as Howard Stark and Peggy Carter, respectively, from previous MCU media. Slattery stated that
his involvement in Ant - Man was ``not that much more ''than his participation in Iron Man 2, while Atwell described her appearance as being`` more of a
cameo''. Abby Ryder Fortson portrays Cassie, the daughter of Lang and Maggie; Gregg Turkington appears as Dale, the manager of a Baskin - Robbins store; and
Martin Donovan plays Mitchell Carson, a former member of S.H.I.E.L.D. who works for Hydra and looks to purchase the Yellowjacket technology. YouTuber Anna Akana
portrays a writer in Luis' story at the end of the film. Garrett Morris, who portrayed Ant - Man in a Saturday Night Live sketch, appears as a taxi driver. Ant
- Man co-creator Stan Lee makes a cameo appearance in the film as a bartender. Chris Evans and Sebastian Stan make uncredited appearances during the
post-credits scene as Steve Rogers / Captain America and Bucky Barnes / Winter Soldier, respectively.
</item 47>

<item 48>
The Paradine Case
The Paradine Case is a 1947 American film noir courtroom drama film, set in England, directed by Alfred Hitchcock and produced by David O. Selznick. The
screenplay was written by Selznick and an uncredited Ben Hecht, from an adaptation by Alma Reville and James Bridie of the novel by Robert Smythe Hichens. The
film stars Gregory Peck, Ann Todd, Alida Valli, Charles Laughton, Charles Coburn, Ethel Barrymore and Louis Jourdan. It tells of an English barrister who falls
in love with a woman who is accused of murder, and how it affects his relationship with his wife.
</item 48>

<item 49>
Gwen Stacy
The character has been portrayed by Bryce Dallas Howard in the 2007 film Spider - Man 3 and by Emma Stone in the 2012 reboot film The Amazing Spider - Man and
its sequel The Amazing Spider - Man 2. In the upcoming 2018 film Spider - Man: Into the Spider - Verse, the character will be voiced by Hailee Steinfeld.
</item 49>

<item 50>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015) and Captain America: Civil War
(2016), for which he garnered praise. He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and
director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and
Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 50>
=== END ITEM id=7a479e8b71c6af98 ===

=== ITEM id=bd1a5873229b5a42 ===
Gold sentences and facts:
Sentence 0: In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro. On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public buildings and possible Confederate assets destroyed.
  Fact 0.0: In 1864, Atlanta became the target of a major Union invasion.
  Fact 0.1: Jeremy F. Gilmer feared in 1864 that Atlanta would become the target of a major Union invasion.
  Fact 0.2: The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles.
  Fact 0.3: The Battle of Peachtree Creek was fought in the area now covered by metropolitan Atlanta.
  Fact 0.4: The Battle of Atlanta was fought in the area now covered by metropolitan Atlanta.
  Fact 0.5: The Battle of Ezra Church was fought in the area now covered by metropolitan Atlanta.
  Fact 0.6: The Battle of Jonesboro was fought in the area now covered by metropolitan Atlanta.
  Fact 0.7: On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta.
  Fact 0.8: John Bell Hood's evacuation of Atlanta followed a five-week siege.
  Fact 0.9: The five-week siege of Atlanta was mounted by Union Gen. William Sherman.
  Fact 0.10: John Bell Hood ordered all public buildings and possible Confederate assets destroyed.
Sentence 1: "Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
  Fact 1.0: 'Dunn Dunn' was produced by Born Immaculate and DJ Pooh.
  Fact 1.1: 'Dunn Dunn' is the second single from Shawty Lo's debut solo album, 'Units in the City'.
  Fact 1.2: Part of Shawty Lo's third single, 'Foolish,' is played at the end of 'Dunn Dunn'.
  Fact 1.3: At the end of the 'Dunn Dunn' video, 'to be continued' is seen on the screen.
Sentence 2: After the Civil War, the federal government established the first system of medical care in the South, known as the Freedmen's Bureau. The government constructed 40 hospitals, employed over 120 physicians, and treated well over one million sick and dying former slaves. The hospitals were short lived, lasting from 1865 to 1870. Freedmen's Hospital in Washington, DC remained in operation until the late nineteenth century, when it became part of Howard University.
  Fact 2.0: After the Civil War, the federal government established the first system of medical care in the South.
  Fact 2.1: The first system of medical care in the South established by the federal government was known as the Freedmen's Bureau.
  Fact 2.2: The Freedmen's Bureau constructed 40 hospitals.
  Fact 2.3: The Freedmen's Bureau employed over 120 physicians.
  Fact 2.4: The Freedmen's Bureau treated well over one million sick and dying former slaves.
  Fact 2.5: The Freedmen's Bureau hospitals were short lived, lasting from 1865 to 1870.
  Fact 2.6: Freedmen's Hospital in Washington, DC remained in operation until the late nineteenth century.
  Fact 2.7: Freedmen's Hospital in Washington, DC became part of Howard University in the late nineteenth century.
Sentence 3: The discography of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia. Shawty Lo embarked on his career with the Southern hip hop group D4L. The discography consists of one studio album, one posthumous album, 15 mixtapes and 20 singles (including 12 as a featured artist).
  Fact 3.0: Shawty Lo is an American hip hop recording artist from Atlanta, Georgia.
  Fact 3.1: Shawty Lo has a discography.
  Fact 3.2: Shawty Lo embarked on his career with the Southern hip hop group D4L.
  Fact 3.3: Shawty Lo's discography consists of one studio album.
  Fact 3.4: Shawty Lo's discography consists of one posthumous album.
  Fact 3.5: Shawty Lo's discography consists of 15 mixtapes.
  Fact 3.6: Shawty Lo's discography consists of 20 singles.
  Fact 3.7: Shawty Lo's discography includes 12 singles as a featured artist.

Retrieved items:
<item 1>
Shawty Lo discography
The discography of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia. Shawty Lo embarked on his career with the Southern hip hop group D4L.
The discography consists of one studio album, one posthumous album, 15 mixtapes and 20 singles (including 12 as a featured artist).
</item 1>

<item 2>
Atlanta in the American Civil War
In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the
scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro.
On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public
buildings and possible Confederate assets destroyed.
</item 2>

<item 3>
Grant Park, Atlanta
Grant Park was established in 1883 when Lemuel P. Grant, a successful engineer and businessman, gave the city of Atlanta 100 acres (40 ha) in the newly
developed ``suburb ''where he lived. In 1890, the city acquired another 44 acres (18 ha) for the park and appointed its first park commissioner, Sidney Root. In
1903, the Olmsted Brothers (sons of Frederick Law Olmsted) were hired to create a plan for the park. The original park included a lake, named Lake Abana, to
handle storm - water runoff.
</item 3>

<item 4>
Loew's Grand Theatre
Loew's Grand Theater, originally DeGive's Grand Opera House, was a movie theater at the corner of Peachtree and Forsyth Streets in downtown Atlanta, Georgia, in
the United States. It was most famous as the site of the 1939 premiere of "Gone with the Wind", which was attended by the stars of the film, except for the
African Americans who appeared in it, who were also excluded from the souvenir program. (They were to be segregated and be in the "colored-only" regions if they
were to be present in the theaters at all.)
</item 4>

<item 5>
Dunn Center, North Dakota
Dunn Center is a city in Dunn County, North Dakota, United States. The population was 146 at the 2010 census. Dunn Center was founded in 1914.
</item 5>

<item 6>
Parker F. Dunn
Parker F. Dunn (August 8, 1890 – October 23, 1918) was an American soldier serving in the United States Army during World War I who received the Medal of Honor
for bravery.
</item 6>

<item 7>
Dunn Dunn
"Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third
single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
</item 7>

<item 8>
History of health care reform in the United States
After the Civil War, the federal government established the first system of medical care in the South, known as the Freedmen's Bureau. The government
constructed 40 hospitals, employed over 120 physicians, and treated well over one million sick and dying former slaves. The hospitals were short lived, lasting
from 1865 to 1870. Freedmen's Hospital in Washington, DC remained in operation until the late nineteenth century, when it became part of Howard University.
</item 8>

<item 9>
Stephen Dunn (sound engineer)
Stephen Dunn (December 26, 1894 – February 3, 1980) was an American sound engineer. He won two Academy Awards in the category Best Sound Recording and was
nominated twice more in the same category.
</item 9>

<item 10>
Dunbar Hospital
The Dunbar Hospital was the first hospital for the black community in Detroit, Michigan. It is located at 580 Frederick Street, and is currently the
administrative headquarters of the Detroit Medical Society. It was listed on the National Register of Historic Places in 1979.
</item 10>
=== END ITEM id=bd1a5873229b5a42 ===

=== ITEM id=2b61784bc1a08888 ===
Gold sentences and facts:
Sentence 0: Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville. Previously she taught for Max the Mutt Animation School in Toronto. She will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
  Fact 0.0: Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville.
  Fact 0.1: Turner previously taught for Max the Mutt Animation School in Toronto.
  Fact 0.2: Turner will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
Sentence 1: Care Bears: Journey to Joke-a-lot is a 2004 children's animated feature film, produced by Nelvana Limited and released by Lions Gate Home Entertainment. Directed by Mike Fallows and written by Jeffrey Alan Schecter, this was the fourth film to star the Care Bears and their first in 17 years. This was also the first one in the franchise to be computer-animated.
  Fact 1.0: Care Bears: Journey to Joke-a-lot is a 2004 children's animated feature film.
  Fact 1.1: Care Bears: Journey to Joke-a-lot was produced by Nelvana Limited.
  Fact 1.2: Care Bears: Journey to Joke-a-lot was released by Lions Gate Home Entertainment.
  Fact 1.3: Care Bears: Journey to Joke-a-lot was directed by Mike Fallows.
  Fact 1.4: Care Bears: Journey to Joke-a-lot was written by Jeffrey Alan Schecter.
  Fact 1.5: Care Bears: Journey to Joke-a-lot was the fourth film to star the Care Bears.
  Fact 1.6: Care Bears: Journey to Joke-a-lot was the first Care Bears film in 17 years.
  Fact 1.7: Care Bears: Journey to Joke-a-lot was the first film in the Care Bears franchise to be computer-animated.
Sentence 2: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open air terminal, Gray Line Terminal.
  Fact 2.0: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada.
  Fact 2.1: The Toronto Coach Terminal is located at 610 Bay Street, in the city's Downtown.
  Fact 2.2: The Toronto Coach Terminal is owned by Toronto Coach Terminal Inc.
  Fact 2.3: Toronto Coach Terminal Inc. is a wholly owned subsidiary of the Toronto Transit Commission (TTC).
  Fact 2.4: The TTC managed the Toronto Coach Terminal directly until July 8, 2012.
  Fact 2.5: On July 8, 2012, the Toronto Coach Terminal was leased out in its entirety to bus lines Coach Canada and Greyhound Canada.
  Fact 2.6: The lease of the Toronto Coach Terminal to Coach Canada and Greyhound Canada was for $1.2 million annually.
  Fact 2.7: The Toronto Coach Terminal opened in 1931 as the Gray Coach Terminal.
  Fact 2.8: The Gray Coach Terminal was an Art Deco style terminal.
  Fact 2.9: The Gray Coach Terminal was home base for Gray Coach, an interurban bus service then owned by the TTC.
  Fact 2.10: The Gray Coach Terminal replaced an earlier open air terminal, Gray Line Terminal.

Retrieved items:
<item 1>
Stansted Transit
Stansted Transit Buses Ltd was a bus operating company based in Braintree, with an outstation at Saffron Walden, United Kingdom.
</item 1>

<item 2>
Care Bears: Journey to Joke-a-lot
Care Bears: Journey to Joke-a-lot is a 2004 children's animated feature film, produced by Nelvana Limited and released by Lions Gate Home Entertainment.
Directed by Mike Fallows and written by Jeffrey Alan Schecter, this was the fourth film to star the Care Bears and their first in 17 years. This was also the
first one in the franchise to be computer-animated.
</item 2>

<item 3>
PD-4501 Scenicruiser
The GMC PD-4501 Scenicruiser, manufactured by General Motors for The Greyhound Corporation, was a three-axle monocoque two-level coach used by Greyhound from
July 1954 into the mid-70's. 1,001 were made between 1954 and 1956.
</item 3>

<item 4>
Kipling GO Station
Kipling GO Station is a GO Transit railway station along the Milton line rail corridor in the Greater Toronto Area, Ontario, Canada. It is located at 27 St.
Albans Road in the Islington-City Centre West neighbourhood of Toronto (formerly Etobicoke), near Dundas Street. It is connected to the TTC's Kipling station on
the Bloor-Danforth subway line which is right underneath it.
</item 4>

<item 5>
Toronto Coach Terminal
The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's
Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station
directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as
the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open
air terminal, Gray Line Terminal.
</item 5>

<item 6>
Philadelphia
Philadelphia is also a major hub for Greyhound Lines, which operates 24-hour service to points east of the Mississippi River. Most of Greyhound's services in
Philadelphia operate to/from the Philadelphia Greyhound Terminal, located at 1001 Filbert Street in Center City Philadelphia. In 2006, the Philadelphia
Greyhound Terminal was the second busiest Greyhound terminal in the United States, after the Port Authority Bus Terminal in New York. Besides Greyhound, six
other bus operators provide service to the Center City Greyhound terminal: Bieber Tourways, Capitol Trailways, Martz Trailways, Peter Pan Bus Lines, Susquehanna
Trailways, and the bus division for New Jersey Transit. Other services include Megabus and Bolt Bus.
</item 6>

<item 7>
Bussen Trafikkselskap
Bussen Trafikkselskap was a Norwegian bus company that operated the "yellow" city bus in Kristiansand and surrounding areas Vennesla, Søgne and Songdalen. The
company had about 300 employees and operates on contract with Vest-Agder Kollektivtrafikk. Nettbuss Sør (blue buses) took over the local buses in Kristiansand
01.01.2011.
</item 7>

<item 8>
Vaughan Mills Terminal
Vaughan Mills Terminal is a transit terminal in York Region, Ontario, Canada, at 1 Bass Pro Mills Drive, near the northeast corridor of Vaughan Mills and the
intersection of Rutherford Road and Jane Street in Vaughan, Ontario. As of 2017, oneRide ticket machines are installed at this terminal.
</item 8>

<item 9>
New York City
New York City's public bus fleet is the largest in North America, and the Port Authority Bus Terminal, the main intercity bus terminal of the city, serves 7,000
buses and 200,000 commuters daily, making it the busiest bus station in the world.
</item 9>

<item 10>
Hotels in Toronto
Hotels in Toronto have been some of the most prominent buildings in the city and the hotel industry is one of the city's most important. The Greater Toronto
Area has 183 hotels with a total of almost 36,000 rooms. In 2010, there were 8.9 million room nights sold. Toronto is a popular tourist destination, with it
having the 6th highest room occupancy rate in North America, but about two thirds of rooms are taken by commercial, government, or convention travellers.
</item 10>
=== END ITEM id=2b61784bc1a08888 ===

=== ITEM id=95ec992d9617ed61 ===
Gold sentences and facts:
Sentence 0: The construction of the Kuybyshev Dam and Hydroelectric Station on the Volga River in the 1950s created the Kuybyshev Reservoir, which covered the existing location of the city, and it was completely rebuilt on a new site. In 1964, the city was renamed Tolyatti (after Palmiro Togliatti, the longest-serving secretary of the Italian Communist Party).
  Fact 0.0: The Kuybyshev Dam and Hydroelectric Station was built on the Volga River in the 1950s.
  Fact 0.1: The construction of the Kuybyshev Dam and Hydroelectric Station created the Kuybyshev Reservoir.
  Fact 0.2: The Kuybyshev Reservoir covered the existing location of the city.
  Fact 0.3: The city was completely rebuilt on a new site.
  Fact 0.4: In 1964, the city was renamed Tolyatti.
  Fact 0.5: Tolyatti was named after Palmiro Togliatti.
  Fact 0.6: Palmiro Togliatti was the longest-serving secretary of the Italian Communist Party.
Sentence 1: Ravil Velimukhamedovich Aryapov (; born February 1, 1948 in Stavropol, now Tolyatti) is a Russian professional football coach and a former player. As of July 2009, he is an assistant coach with the reserve team of FC Krylia Sovetov Samara.
  Fact 1.0: Ravil Velimukhamedovich Aryapov was born on February 1, 1948.
  Fact 1.1: Ravil Velimukhamedovich Aryapov was born in Stavropol, now Tolyatti.
  Fact 1.2: Ravil Velimukhamedovich Aryapov is a Russian professional football coach.
  Fact 1.3: Ravil Velimukhamedovich Aryapov is a former football player.
  Fact 1.4: As of July 2009, Ravil Velimukhamedovich Aryapov is an assistant coach with the reserve team of FC Krylia Sovetov Samara.

Retrieved items:
<item 1>
David Chavchavadze
Prince David Chavchavadze (May 20, 1924 – October 5, 2014) was an American author and a former Central Intelligence Agency (CIA) officer of Georgian-Russian
origin.
</item 1>

<item 2>
Ravil Aryapov
Ravil Velimukhamedovich Aryapov (; born February 1, 1948 in Stavropol, now Tolyatti) is a Russian professional football coach and a former player. As of July
2009, he is an assistant coach with the reserve team of FC Krylia Sovetov Samara.
</item 2>

<item 3>
Vladimir Veksler
Veksler's family moved from Zhitomir to Moscow in 1915. In 1931 he graduated from the Moscow Power Engineering Institute. He began working at the Lebedev
Physical Institute in 1936, and became involved in particle detector development and the study of cosmic rays. He participated in a number of expeditions to the
Pamir Mountains and to Mount Elbrus, which were devoted to the study of cosmic ray composition. In 1944, he began working in the field of accelerator physics,
where he became famous for the invention of the microtron, and the development of the synchrotron in independence to Edwin McMillan, pursuing the development of
modern particle accelerators.
</item 3>

<item 4>
Rostov
Rostov () is a town in Yaroslavl Oblast, Russia, one of the oldest in the country and a tourist center of the Golden Ring. It is located on the shores of Lake
Nero, northeast of Moscow. Population:
</item 4>

<item 5>
Alexander Military Law Academy
Alexander Military Law Academy () (1867–1917) was an educational institution in Russian Empire that provided military law education for officers of Russian Army
and Fleet. It was established in 1867 and named after his founder, Emperor Alexander II of Russia in 1908. The Academy was situated in St. Petersburg by 96
Moika Embankment, along with many other institutions of military education.
</item 5>

<item 6>
Yakov Chubin
Yakov Chubin also known as Yakov Shub (Mstsislaw, Mogilyov Governorate, 1893 – Moscow, November 1956) served as the seventh General Secretary of the Communist
Party of the Turkmen SSR.
</item 6>

<item 7>
Yaroslavl
Yaroslavl () is a city and the administrative center of Yaroslavl Oblast, Russia, located northeast of Moscow. The historic part of the city, a World Heritage
Site, is located at the confluence of the Volga and the Kotorosl Rivers. It is one of the Golden Ring cities, a group of historic cities northeast of Moscow
that have played an important role in Russian history. In 2010, the city had a population of 591,486.
</item 7>

<item 8>
Oleg Petrovich Orlov
Oleg Petrovich Orlov (born April 4, 1953 in Moscow) is a biologist, participator in post-soviet human rights movements in Russia, chairman of the Board of Human
Rights Center “Memorial,” executive board member of the Center's International, Historic-Educational Society. From 2004-2006 was in the President of the Russian
Federation's council for the development of civil society and human rights institutions. Laureate of the “For Freedom of Thought” award, given in honor of
Andrei Sakharov (2009). Member of the federal political council movement “Solidarity.”
</item 8>

<item 9>
Richard Ravitch
Richard Ravitch (born July 7, 1933) is an American politician and businessman who served as Lieutenant Governor of New York from 2009 to 2010. He was appointed
to the position in July 2009 by New York Governor David Paterson. A native of New York City, he earned a law degree from Yale Law School and has worked in his
family's real estate development business, a number of government and government-appointed positions, including with the New York State Urban Development
Corporation and Metropolitan Transportation Authority, and in private industry, including tenures as chairman of the Bowery Savings Bank and as the chief owner
representative in labor negotiations for Major League Baseball.
</item 9>

<item 10>
Ural Rakhimov
Ural Murtazovich Rakhimov (; , "Räximov Ural Mortaza ulı") (born December 13, 1961) is a Russian businessman of Bashkir ethnicity. Rakhimov is the 191st richest
man in Russia with a net worth of US$500 million as of 2011.
</item 10>

<item 11>
Qara Qarayev (Baku Metro)
Qara Qarayev is a Baku Metro station. It was opened on November 6, 1972. It was previously called Avrora and is named after Qara Qarayev.
</item 11>

<item 12>
Alexander Golitzen
Prince Alexander Golitzen (Golitsyn), (Moscow, February 28, 1908San Diego, July 26, 2005) was a Russian-born American production designer who oversaw art
direction on more than 300 movies.
</item 12>

<item 13>
Vladimir Rapoport
Vladimir Abramovich Rapoport (; 6 November 1907, Vitebsk – 17 June 1975, Moscow) was a Soviet cinematographer. Vladimir Rapoport received the Stalin Prize four
times: in 1942, 1946, 1949, 1951 and the USSR State Prize in 1971.
</item 13>

<item 14>
Avicenna
Avicenna was born c. 980 in Afšana, a village near Bukhara (in present-day Uzbekistan), the capital of the Samanids, a Persian dynasty in Central Asia and
Greater Khorasan. His mother, named Setareh, was from Bukhara; his father, Abdullah, was a respected Ismaili scholar from Balkh, an important town of the
Samanid Empire, in what is today Balkh Province, Afghanistan, although this is not universally agreed upon. His father worked in the government of Samanid in
the village Kharmasain, a Sunni regional power. After five years, his younger brother, Mahmoud, was born. Avicenna first began to learn the Quran and literature
in such a way that when he was ten years old he had essentially learned all of them.
</item 14>

<item 15>
Alek Rapoport
Alek Rapoport (November 24, 1933, Kharkiv, Ukraine SSR – February 4, 1997, San Francisco) was a Russian Nonconformist artist, art theorist and teacher.
</item 15>

<item 16>
Ulyanovsk Oblast
Ulyanovsk Oblast (Russian: Улья́новская о́бласть, Ulyanovskaya oblast) is a federal subject of Russia (an oblast). It is located in the Volga Federal District.
Its administrative center is the city of Ulyanovsk. Population: 1,292,799 (2010 Census).
</item 16>

<item 17>
Tolyatti
The construction of the Kuybyshev Dam and Hydroelectric Station on the Volga River in the 1950s created the Kuybyshev Reservoir, which covered the existing
location of the city, and it was completely rebuilt on a new site. In 1964, the city was renamed Tolyatti (after Palmiro Togliatti, the longest-serving
secretary of the Italian Communist Party).
</item 17>

<item 18>
Marc Aryan
Henri Markarian, better known as Marc Aryan (14 November 1926 in Valence, France – 30 November 1985 in Ohain, Belgium), was a French-Belgian singer, songwriter,
and record producer of Armenian descent born as a French citizen, who also acquired Belgian citizenship after a long residency in the country.
</item 18>

<item 19>
Victor Denisov
Victor L. Denisov (Victor Leonovich Denisov) (17 January 1944, Moscow, USSR) – a Russian playwright. The author of 33 plays. Known for depicting reality in
forms and displays that are not typical to the Russian theater. A member of the Moscow Writers Union (1995) and of the Theater Workers Union of the Russian
Federation. A specialist in American 20th century drama. A translator of more than 20 plays from English, as well as of novels, novellas, short stories and
essays. Ph.D. in philology (1982).
</item 19>

<item 20>
Vasik Rajlich
Vasik Rajlich (born 1971 in Cleveland, Ohio) is an International Master in chess and the author of Rybka, previously one of the strongest chess playing programs
in the world. Rajlich is a dual Czechoslovakian-American citizen by birth; he was born in the United States of America to Czech parents, at that time graduate
students, but grew up in Prague. He later spent years in the United States as a student, graduating from MIT.
</item 20>
=== END ITEM id=95ec992d9617ed61 ===
