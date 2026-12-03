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

=== ITEM id=c8679c68ed040a36 ===
Gold sentences and facts:
Sentence 0: Batman: Under the Red Hood is a 2010 American animated superhero direct - to - video film produced by Warner Bros. Animation and released by Warner Home Video. It is the eighth feature in the DC Universe Animated Original Movies series. It was released on July 27, 2010. The film stars Bruce Greenwood as Bruce Wayne / Batman, Jensen Ackles as the Red Hood / Jason Todd, John DiMaggio as the Joker, Neil Patrick Harris as Nightwing / Dick Grayson, Jason Isaacs as Ra's al Ghul, and Wade Williams as Black Mask. The screenplay was written by Judd Winick, who also wrote the ``Under the Hood ''run in the monthly Batman comic.
  Fact 0.0: Batman: Under the Red Hood is a 2010 American animated superhero direct-to-video film.
  Fact 0.1: Batman: Under the Red Hood was produced by Warner Bros. Animation.
  Fact 0.2: Batman: Under the Red Hood was released by Warner Home Video.
  Fact 0.3: Batman: Under the Red Hood is the eighth feature in the DC Universe Animated Original Movies series.
  Fact 0.4: Batman: Under the Red Hood was released on July 27, 2010.
  Fact 0.5: Bruce Greenwood stars as Bruce Wayne / Batman in Batman: Under the Red Hood.
  Fact 0.6: Jensen Ackles stars as the Red Hood / Jason Todd in Batman: Under the Red Hood.
  Fact 0.7: John DiMaggio stars as the Joker in Batman: Under the Red Hood.
  Fact 0.8: Neil Patrick Harris stars as Nightwing / Dick Grayson in Batman: Under the Red Hood.
  Fact 0.9: Jason Isaacs stars as Ra's al Ghul in Batman: Under the Red Hood.
  Fact 0.10: Wade Williams stars as Black Mask in Batman: Under the Red Hood.
  Fact 0.11: The screenplay of Batman: Under the Red Hood was written by Judd Winick.
  Fact 0.12: Judd Winick also wrote the 'Under the Hood' run in the monthly Batman comic.
Sentence 1: "Nothing Suits Me Like a Suit" is a song performed by Neil Patrick Harris and the cast of the comedy series "How I Met Your Mother" from the 100th episode "Girls Versus Suits". Carter Bays and Craig Thomas were nominated for the Primetime Emmy Award for Outstanding Original Music and Lyrics for writing the song.
  Fact 1.0: 'Nothing Suits Me Like a Suit' is a song performed by Neil Patrick Harris and the cast of the comedy series How I Met Your Mother.
  Fact 1.1: 'Nothing Suits Me Like a Suit' is from the 100th episode of How I Met Your Mother, 'Girls Versus Suits'.
  Fact 1.2: Carter Bays and Craig Thomas were nominated for the Primetime Emmy Award for Outstanding Original Music and Lyrics for writing 'Nothing Suits Me Like a Suit'.

Retrieved items:
<item 1>
Manu Bennett
Jonathan Manu Bennett (born 10 October 1969) is a New Zealand - Australian actor. He is primarily known for portraying characters in epic fantasy works, such as
Crixus in the TV series Spartacus, Allanon in The Shannara Chronicles, Slade Wilson / Deathstroke in Arrow, and Azog the Defiler in the Hobbit film trilogy.
</item 1>

<item 2>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 2>

<item 3>
Secret of the Wings
Jeff Bennett as Clank, a large tinker fairy. Jane Horrocks as Fairy Mary, the oversee of all tinker fairies. Jodi Benson as Healing Fairy. Kari Wahlgren as
Receptionist. Thomas Lennon as Reading Fairy. Ben Diskin as Slush, a Glacier Fairy. Jesse McCartney as Terence, a dust fairy. Jeff Bennett as Fairy Gary, the
oversee of all dust fairy. Kathy Najimy as The Minister of Summer. John DiMaggio as The Minister of Autumn. Steve Valentine as The Minister of Spring. Dee
Bradley Baker as Cheese / Fiona / Blaze. Anjelica Huston as Queen Clarion, the queen of all Pixie Hollow and Lord Milori's love interest.
</item 3>

<item 4>
David Henrie
Henrie guest starred in many shows such as Providence, Without a Trace, The Mullets, Judging Amy, The D.A., Jack & Bobby, NCIS, House, and Cold Case. Before his
role on Wizards of Waverly Place, he had a recurring role on That's So Raven as Cory's friend Larry. Henrie also had a recurring role on How I Met Your Mother,
where he played Ted's future son.
</item 4>

<item 5>
Paint It Black
The song plays during the end credits of the films Full Metal Jacket and The Devil's Advocate. In TV, it was used as the opening theme song to the series Tour
of Duty and for the end credits to part five of The Vietnam War documentary series. It was featured in the Call of Duty: Black Ops III and The Mummy trailers.
The Pittsburgh Pirates of Major League Baseball use the song as part of their ``Black Out ''promotions. An orchestral arrangement of the song has been used in
multiple episodes of the TV series Westworld. R&B singer Ciara would later cover the song for the soundtrack of the 2015 film The Last Witch Hunter.
</item 5>

<item 6>
Batman: Arkham
The first game, Batman: Arkham Asylum (2009), focuses on Batman trying to prevent the Joker from destroying Gotham City after he takes control of Arkham Asylum,
and he is forced to contend with numerous other villains he has incarcerated along the way. The second game, Arkham City (2011), is set a year later, after
Professor Hugo Strange expands Arkham into a massive super-prison enclosing a dilapidated segment of Gotham City; Batman is incarcerated and must uncover the
secret behind Strange's sinister scheme, ``Protocol 10 '', while slowly dying from an illness inflicted by the Joker. The third game, Arkham Origins (2013),
serves as a prequel set five years before Arkham Asylum, in which a younger and less - refined Batman must deal with eight deadly assassins contracted to kill
him by crime lord Black Mask on Christmas Eve, while also encountering the Joker for the first time. The fourth installment, Batman: Arkham Knight (2015), is
Rocksteady's conclusion to the series.
</item 6>

<item 7>
Adewale Akinnuoye-Agbaje
Adewale Akinnuoye - Agbaje (/ ˌædeɪˈwɑːleɪ ˌækɪˈnuː. eɪ ɑː ɡˈbɑːdʒeɪ /; born 22 August 1967) is an English actor and former fashion model. He is best known for
his roles as Lock - Nah in The Mummy Returns, Nykwana Wombosi in The Bourne Identity, Mr. Eko on Lost, and Simon Adebisi on Oz. His more recent roles include
Malko in the fifth season of the HBO series Game of Thrones, providing the voice to the title character on the animated series Major Lazer, Dave Duerson in the
NFL biopic drama Concussion, and Killer Croc in Suicide Squad.
</item 7>

<item 8>
Zach McGowan
Zachary Brendan McGowan (born May 5, 1980) is an American film and television actor and voice - over artist. He is known for his roles in television series
Shameless as Jody, Agents of S.H.I.E.L.D. as Anton Ivanov / The Superior, Black Sails as Charles Vane, and The 100 as Roan. Other highlights include parts in
the films Terminator Salvation, The Hunt for Eagle One, and the sequel The Hunt for Eagle One: Crash Point. He guest - starred in the television series Numbers,
CSI: Miami, and Cold Case, with voice - over work for the Scream Awards, Animal Planet and the video games Tom Clancy's Ghost Recon: Future Soldier, Resident
Evil: Operation Raccoon City, and Iron Man.
</item 8>

<item 9>
San Andreas (film)
On October 14, 2013, Dwayne Johnson closed a deal to star in the film, playing the role of a helicopter pilot searching for his daughter after an earthquake. On
February 4, 2014, Alexandra Daddario joined the cast. On March 12, 2014, Carla Gugino joined the cast, reuniting with Dwayne Johnson, with whom she starred in
Race to Witch Mountain and Faster. On March 14, 2014, Game of Thrones actor Art Parkinson joined the film's cast. On April 1, 2014, Archie Panjabi joined the
earthquake film. On April 5, 2014, Todd Williams also joined the film, to play Marcus Crowlings, an old Army friend of Johnson's character. On April 15, 2014,
Colton Haynes was added to the cast of the film. On April 29, Ioan Gruffudd joined the cast of the film. Gruffudd played Daniel Reddick, a wealthy real estate
developer who is dating Johnson's character's estranged wife. On May 28, Will Yun Lee joined the cast to play Dr.
</item 9>

<item 10>
Nathan Scott
Occupation Sports agent (for Fortitude) Former: Basketball coach (Tree Hill Ravens) Basketball player in the NBA (Point guard for the Charlotte Bobcats)
</item 10>

<item 11>
Wonder Woman (2017 film)
In late 2013, Zack Snyder cast Gal Gadot in the role of Wonder Woman for the 2016 film, Batman v Superman: Dawn of Justice over Élodie Yung and Olga Kurylenko.
Some fans initially reacted to this choice by criticizing Gadot's appearance. Snyder would later comment on his decision to cast Gadot, stating that he
</item 11>

<item 12>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Antonio Banderas as Burger Beard, the pirate who stole the Krabby Patty formula Matt Berry as the voice of Bubbles, a time - traveling dolphin
Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as the voice of Perch Perkins and other fish characters Nolan North as the voice of
Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 12>

<item 13>
James Remar
William James Remar (born December 31, 1953), is an American actor and voice actor. He played Richard, the on - off tycoon boyfriend of Kim Cattrall's character
in Sex and the City, Ajax in The Warriors (1979), homicidal maniac Albert Ganz in the thriller 48 Hrs. (1982), gangster Dutch Schultz in The Cotton Club (1984),
Lord Raiden in Mortal Kombat: Annihilation (1997), Giuseppe Salvatore in The CW TV series The Vampire Diaries, Jack Duff in Miracle on 34th Street (1994), and
Harry Morgan in the Showtime TV series Dexter. Since 2009, he has done voiceover work in ads for Lexus luxury cars. James Remar also studied acting at The
Neighborhood Playhouse School of the Theatre in New York City.
</item 13>

<item 14>
Jason Mewes
Jason Edward Mewes (born June 12, 1974) is an American television and film actor, film producer and internet radio show host. He has played Jay, the vocal half
of the duo Jay and Silent Bob, in longtime friend Kevin Smith's films.
</item 14>

<item 15>
White Queen (Through the Looking-Glass)
White Queen Alice character Alice and the White Queen. Art by John Tenniel (1865) First appearance Through the Looking - Glass Created by Lewis Carroll
Portrayed by Anne Hathaway (Alice in Wonderland, Alice Through the Looking Glass) Emma Rigby (Once Upon a Time in Wonderland) Information Species Human Gender
Female Occupation Queen Spouse (s) White King Children Lily (a pawn) Nationality Looking - Glass Land
</item 15>

<item 16>
Stephen Russell
Stephen Russell is an American actor, writer, theater director, and voice actor best known for his voice acting in the "Thief" video game series as the
protagonist Garrett and the Mister Handys in the "Fallout" series.
</item 16>

<item 17>
Andy Serkis
In 2015, Serkis began playing Ulysses Klaue in the Marvel Cinematic Universe, beginning with Avengers: Age of Ultron, which will be followed by Black Panther
(2018). Serkis has his own production company and motion capture workshop, The Imaginarium Studios in London, which he used for Jungle Book. He made his
directorial debut with Imaginarium's 2017 film Breathe.
</item 17>

<item 18>
Neal Hefti
Neal Paul Hefti (October 29, 1922 -- October 11, 2008) was an American jazz trumpeter, composer, and arranger. He wrote music for The Odd Couple movie and TV
series and for the Batman TV series.
</item 18>

<item 19>
Ant-Man (film)
Additionally, John Slattery and Hayley Atwell reprise their roles as Howard Stark and Peggy Carter, respectively, from previous MCU media. Slattery stated that
his involvement in Ant - Man was ``not that much more ''than his participation in Iron Man 2, while Atwell described her appearance as being`` more of a
cameo''. Abby Ryder Fortson portrays Cassie, the daughter of Lang and Maggie; Gregg Turkington appears as Dale, the manager of a Baskin - Robbins store; and
Martin Donovan plays Mitchell Carson, a former member of S.H.I.E.L.D. who works for Hydra and looks to purchase the Yellowjacket technology. YouTuber Anna Akana
portrays a writer in Luis' story at the end of the film. Garrett Morris, who portrayed Ant - Man in a Saturday Night Live sketch, appears as a taxi driver. Ant
- Man co-creator Stan Lee makes a cameo appearance in the film as a bartender. Chris Evans and Sebastian Stan make uncredited appearances during the
post-credits scene as Steve Rogers / Captain America and Bucky Barnes / Winter Soldier, respectively.
</item 19>

<item 20>
Batman: Arkham
Set one year after the events of Arkham City, Arkham Knight sees Batman facing Scarecrow along with the mysterious Arkham Knight (and his militia), who have
seized control of Gotham in a plan to destroy Batman, both physically and mentally, as well as the city.
</item 20>

<item 21>
Cosmic Boy
BULLET::::- Cosmic Boy, along with Saturn Girl and Lightning Lad, made his live-action debut in the eleventh episode of the eighth season of the CW series
"Smallville", portrayed by actor Ryan Kennedy. In the episode, Rokk is seen as the silent leader type. The most determined of the group, Rokk comes the closest
to killing Chloe Sullivan, only to be stopped by Clark Kent, who informs Rokk that any Legion inspired by him should never resort to murder. When the group does
defeat Brainiac by extracting him from Chloe - Rokk playing a crucial role as he magnetically extracts the particles of Brainiac from her body - Rokk changes
the Legion rules accordingly. Just before he leaves, Rokk warns Clark of the days ahead, telling him to be careful. Though mainly referred to as Rokk, Lightning
Lad calls him "Cos" at one point in the episode. He later returns in the season finale to give Clark a new Legion ring after his was destroyed in "Infamous" and
warns him that nothing can stop Doomsday from killing him. He gives Clark the ring and tells him to send Doomsday to the future, as the Legion is prepared to
fight him there.
</item 21>

<item 22>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 22>

<item 23>
Aurora Teagarden
Bruce Dawson as John Queensland, an active member of the Real Murders Club who shares Aurora's passion to solve murders and later starts dating Aurora's mother
</item 23>

<item 24>
Robin (character)
Robin is the name of several fictional superheroes appearing in American comic books published by DC Comics. The character was originally created by Bob Kane,
Bill Finger, and Jerry Robinson, to serve as a junior counterpart to the superhero Batman. The character's first incarnation, Dick Grayson, debuted in Detective
Comics # 38 (April 1940). Conceived as a way to attract young readership, Robin garnered overwhelmingly positive critical reception, doubling the sales of the
Batman titles. The early adventures of Robin included Star Spangled Comics # 65 -- 130 (1947 -- 1952), which was the character's first solo feature. Robin made
regular appearances in Batman related comic books and other DC Comics publications from 1940 through the early 1980s until the character set aside the Robin
identity and became the independent superhero Nightwing. The team of Batman and Robin has commonly been referred to as the Caped Crusaders or Dynamic Duo.
</item 24>

<item 25>
Wrong Side of Town
Wrong Side of Town is a 2010 American action film written, produced and directed by David DeFalco, scored by Jim Kaufman, and starring Rob Van Dam and Dave
Bautista. The film was released on direct-to-DVD in the United States on February 23, 2010.
</item 25>

<item 26>
John Kassir
He is also known for his various roles in season 1 of The Amanda Show. He voiced the Ice King in the original Adventure Time pilot but was replaced by Tom Kenny
for the series. He also provided additional voice over work for Sonic the Hedgehog, Eek! The Cat, The Brothers Flub, Dead Rising, Casper's Scare School, Spider
- Man 3, Curious George 2: Follow That Monkey!, Diablo III, Monsters University, The Prophet, Halo 5: Guardians and The Secret Life of Pets.
</item 26>

<item 27>
Hugo Weaving
Hugo Wallace Weaving (born 4 April 1960) is a British - Australian film and stage actor. He is best known for playing Agent Smith in The Matrix trilogy (1999 --
2003), Elrond in The Lord of the Rings (2001 -- 2003) and The Hobbit (2012 -- 2014) film trilogies, V in V for Vendetta (2006), Red Skull in Captain America:
The First Avenger (2011) and Tom Doss in Hacksaw Ridge (2016).
</item 27>

<item 28>
Snow White and the Huntsman
Kristen Stewart as Snow White Raffey Cassidy as young Snow White Chris Hemsworth as Eric the Huntsman Charlize Theron as Queen Ravenna, Snow White's evil
stepmother Izzy Meikle - Small as young Ravenna Sam Claflin as William, son of Duke Hammond Xavier Atkins as young William Sam Spruell as Finn, Ravenna's
brother and enforcer Elliot Reeve as young Finn Vincent Regan as Duke Hammond, William's father Lily Cole as Greta, a young girl who befriends Snow White Noah
Huntley as King Magnus, Snow White's father Liberty Ross as Queen Eleanor, Snow White's mother Chris Obi as the voice of Mirror Man, the physical form of the
Magic Mirror Rachael Stirling as Anna Hattie Gotobed as Lily Greg Hicks as Black Knight General Peter Ferdinando as Black Knight Anastasia Hille as Ravenna's
Mother
</item 28>

<item 29>
Lilla Crawford
Lilla Crawford (born March 28, 2001) is an American actress best known for portraying the title role in the 2012 Broadway revival of Annie. She made her feature
- film debut playing Little Red Riding Hood in the 2014 Disney film Into the Woods. Since 2017, Crawford has voiced the leading character in the Nickelodeon
series Sunny Day.
</item 29>

<item 30>
Deepwater Horizon (film)
On August 19, 2014, casting began, with actor Mark Wahlberg added in the lead role of the film. Wahlberg plays Mike Williams, a real - life electronics
technician on the Deepwater Horizon oil rig. On March 18, 2015, Gina Rodriguez was set to play a woman named Andrea Fleytas, who was on the bridge on board the
Deepwater Horizon at the time of the blowout, and frantically tried to contact the Coast Guard. On April 10, 2015, Deadline reported that Dylan O'Brien was in
talks to play Caleb Holloway. Kurt Russell joined the film on the same day O'Brien was in talks. Soon after, John Malkovich was confirmed cast, as a BP
representative who fatally underestimates the dangers of working on the rig. Kate Hudson was announced as a cast member in May, 2015, and playing the wife of
Wahlberg's character; her role will be her first on - screen pairing with Russell, her stepfather, although they shared no dialogue in the film.
</item 30>

<item 31>
Howard the Duck (film)
Howard the Duck is a 1986 American comic science fiction film directed by Willard Huyck and starring Lea Thompson, Jeffrey Jones, and Tim Robbins. Based on the
Marvel comic book of the same title, the film was produced by Gloria Katz and written by Huyck and Katz, with George Lucas as executive producer. The screenplay
was originally intended to be an animated film, but the film adaptation became live-action because of a contractual obligation. Although several TV adaptations
of Marvel characters had aired during the preceding 21 years, this was the first theatrically released feature film, coming after the serial Captain America.
</item 31>

<item 32>
The Fate of the Furious
Tego Calderón and Don Omar reprise their roles from previous films as Tego Leo and Rico Santos, former members of Dom's team from the Dominican Republic and Rio
de Janeiro, respectively. Luke Evans reprises his role from Fast & Furious 6 (2013) as Owen Shaw, Deckard's younger brother and a former Special Air Service
(SAS) soldier who formerly opposed Dom's team in Europe, and who helps his brother in rescuing Dom's son. Kristofer Hivju appears as Connor Rhodes, Cipher's
enforcer and right - hand man. Helen Mirren makes an uncredited cameo appearance as Magdalene Shaw, the mother of Deckard and Owen Shaw.
</item 32>

<item 33>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 33>

<item 34>
Robin in other media
The Dick Grayson version of Robin made his first appearance during the first season of Batman: The Animated Series (1992 -- 1995), voiced by Loren Lester. He
only made occasional appearances due to Bruce Timm's insistence that Batman worked best as a solo hero as already proven in the first two Burton films. The
second season was known as The Adventures of Batman and Robin, as per orders of the Warner Bros. executives who wished for more frequent appearances of Robin to
be made throughout the season. The Robin costume is identical to Tim Drake's Robin costume from the comics.
</item 34>

<item 35>
The Lone Ranger (2013 film)
The Lone Ranger is a 2013 American western action film directed by Gore Verbinski from a screenplay written by Justin Haythe, Ted Elliott, and Terry Rossio.
Based on the radio series of the same name, the film stars Johnny Depp as Tonto, the narrator of the events, and Armie Hammer as John Reid, the Lone Ranger. It
relates Tonto's memories of the duo's earliest efforts to subdue local villainy and bring justice to the American Old West. William Fichtner, Barry Pepper, Ruth
Wilson, James Badge Dale, Tom Wilkinson, and Helena Bonham Carter also are featured in supporting roles. It is the first theatrical film featuring the Lone
Ranger and Tonto characters in the more than 32 years following William A. Fraker's 1981 film, The Legend of the Lone Ranger.
</item 35>

<item 36>
Batman Beyond
Batman Beyond (known as Batman of the Future in Latin America, Europe, Asia and Australia) is an American animated television series developed by Bruce Timm,
Paul Dini, and Alan Burnett and produced by Warner Bros. Animation in collaboration with DC Comics as a continuation of the Batman legacy. Depicting a teenaged
Batman in a futuristic Gotham City under the tutelage of an elderly Bruce Wayne, the series began airing on January 10, 1999, and ended its run on December 18,
2002. After 52 episodes spanning three seasons and one direct-to-video , the series was put on hold for the "Justice League" animated series, despite the
network having announced plans for a fourth season.
</item 36>

<item 37>
Shrek
Mike Myers as Shrek Eddie Murphy as Donkey Cameron Diaz as Princess Fiona John Lithgow as Lord Farquaad Vincent Cassel as ``Monsieur ''Robin Hood Conrad Vernon
as Gingerbread Man Chris Miller as Geppetto / Magic Mirror Cody Cameron as Pinocchio / The Three Little Pigs Simon J. Smith as Three Blind Mice Christopher
Knights as Three Blind Mice and Thelonius Aron Warner as Big Bad Wolf Jim Cummings as Captain of the Guards Kathleen Freeman as Old Woman (Donkey's ex-owner)
Andrew Adamson as Duloc Mascot (a man dressed in a suit that looks like Lord Farquaad) Bobby Block as Baby Bear from the Three Bears Michael Galasso as Peter
Pan Elisa Gabrielli as additional voices
</item 37>

<item 38>
Batman: Under the Red Hood
Batman: Under the Red Hood is a 2010 American animated superhero direct - to - video film produced by Warner Bros. Animation and released by Warner Home Video.
It is the eighth feature in the DC Universe Animated Original Movies series. It was released on July 27, 2010. The film stars Bruce Greenwood as Bruce Wayne /
Batman, Jensen Ackles as the Red Hood / Jason Todd, John DiMaggio as the Joker, Neil Patrick Harris as Nightwing / Dick Grayson, Jason Isaacs as Ra's al Ghul,
and Wade Williams as Black Mask. The screenplay was written by Judd Winick, who also wrote the ``Under the Hood ''run in the monthly Batman comic.
</item 38>

<item 39>
Karen Page
Karen's father, Dr. Paxton Page, fakes his own kidnapping and death so that he can assume the guise of the villain Death's - Head. Karen returns to her parents'
home in Fagan Corners, Vermont to investigate her father's disappearance. Daredevil follows her. In the ensuing battle between Daredevil and Death's Head,
Death's Head spills a vat of molten cobalt over Daredevil, but realizes that Karen is endangered. This brings him back to his senses, and he pushes Daredevil
and Karen to safety. He appears to die in this act of self - sacrifice, when he is coated in the molten cobalt. After the battle with Death's Head, Daredevil
reveals his true identity to Karen. She constantly fears for Matt's safety, but he can not give up fighting crime. Karen eventually leaves him and moves to
California to pursue an acting career. She finds work as an actress in a daytime soap opera.
</item 39>

<item 40>
Streets of Fire
E.G. Daily who played Baby Doll says it was ``a very frustrating thing for me ''to not sing in the film`` Because Diane Lane was singing, and I remember
thinking, ``Ah!'' It was so frustrating for me. It was painful. Because I wanted to be on that stage singing with those guys... But back then I always played
those quirky characters. I did n't get those fancy leads. I got those best friend of the leads, quirky, funny characters. Hookers with a heart of gold. Weirdos.
''
</item 40>

<item 41>
Liam Garrigan
Liam Thomas Garrigan (born 17 October 1981) is an English theatre and television actor. As a youth he attended classes at Kingston upon Hull's Northern Stage
Company and was a student at Wyke College, Kingston upon Hull. His first television role was as Nic Yorke in the BBC continuing drama series Holby City. He is
best known for his roles as Ian Al - Harazi on the Fox series 24: Live Another Day and King Arthur in the ABC series Once Upon a Time and Transformers: The Last
Knight.
</item 41>

<item 42>
The Lego Batman Movie
The Lego Batman Movie is a 2017 3D computer - animated superhero comedy film, produced by Warner Animation Group. It was directed by Chris McKay, and written by
Seth Grahame - Smith, Chris McKenna, Erik Sommers, Jared Stern and John Whittington, and produced by Dan Lin, Roy Lee, Phil Lord and Christopher Miller. Based
on the Lego Batman toy line, the film is an international co-production of the United States, Australia, and Denmark, and the first spin - off installment of
The Lego Movie franchise. The story focuses on the DC Comics character Batman as he attempts to overcome his greatest fear to stop The Joker's latest plan, with
Will Arnett reprising his role as Batman for the film, along with Zach Galifianakis, Michael Cera, Rosario Dawson, and Ralph Fiennes.
</item 42>

<item 43>
Batman: Arkham City
At a press conference held by Bruce Wayne to declare his opposition to Arkham City, TYGER mercenaries arrest and imprison him in Arkham City. Hugo Strange
discloses his knowledge of Wayne's dual identity as Batman before releasing him into the prison's criminal populace. While Strange prepares to commence
"Protocol 10", Wayne obtains his equipment via airdrop from Alfred Pennyworth, allowing him to become Batman. He first saves Catwoman from being executed by
Two-Face, who hopes to gain respect by murdering her. After Joker attempts to assassinate Catwoman, Batman tracks him to his hideout in the Sionis Steelmill,
believing Joker may know the truth behind Protocol 10.There, Batman learns that the unstable properties of the Titan formula are mutating in Joker's blood,
gradually killing him. Joker captures Batman and performs a blood transfusion on him, infecting him with the same fatal disease. Joker also reveals that Gotham
hospitals have been poisoned with his infected blood. Desperate to save himself and innocent citizens, Batman seeks out Mr. Freeze, who had been developing a
cure but has since been kidnapped by the Penguin.
</item 43>

<item 44>
Howl's Moving Castle (film)
Character Japanese English (Disney Release) Sophie (Sofî) (young) Chieko Baisho Emily Mortimer Sophie (old) Jean Simmons Howl (Hauru) Takuya Kimura Christian
Bale Witch of the Waste (Arechi No Majo) Akihiro Miwa Lauren Bacall Calcifer (Karushifā) Tatsuya Gashūin Billy Crystal Markl (Marukuru) Ryūnosuke Kamiki Josh
Hutcherson Madame Suliman (Sariman) Haruko Kato Blythe Danner Lettie Yayoi Kazuki Jena Malone Honey Mayuno Yasokawa Mari Devon Prince Justin / Turnip Head
(Kakashi No Kabu) Yō Ōizumi Crispin Freeman Madge Rio Kanno Liliana Mumy King of Ingary (Kokuō) Akio Ōtsuka Mark Silverman Hin Daijirō Harada
</item 44>

<item 45>
Black Widow (Natasha Romanova)
Scarlett Johansson portrayed the character in the films Iron Man 2 (2010), The Avengers (2012), Captain America: The Winter Soldier (2014), Avengers: Age of
Ultron (2015) and Captain America: Civil War (2016) as a part of the Marvel Cinematic Universe franchise.
</item 45>

<item 46>
John Kassir
John Kassir (born October 24, 1957) is an American actor and voice actor. He is known as the voice of the Crypt Keeper in HBO's Tales from the Crypt franchise.
Kassir is also known for his role as Ralph in the Off - Broadway show Reefer Madness, as well as its film adaptation, as well as his voice over work as Buster
Bunny (taking over for Charlie Adler late in the final season of Tiny Toon Adventures), Ray ``Raymundo ''Rocket on Rocket Power, the mischievous raccoon Meeko
in Pocahontas and its direct - to - video sequel, Jibolba in the Tak and the Power of Juju video game series, Pete Puma in The Looney Tunes Show, and Deadpool
in X-Men Legends II: Rise of Apocalypse and the Marvel: Ultimate Alliance series. He has also done the voice of Rizzo for the Spyro game, Skylanders: Spyro's
Adventure, and voiced Ghost Roaster in Skylanders: Giants, as well as Short Cut in Skylanders: Trap Team and Pit Boss in Skylanders: Imaginators.
</item 46>

<item 47>
Thanos
The character appears in various Marvel Cinematic Universe films, including The Avengers (2012), portrayed by Damion Poitier, and Guardians of the Galaxy
(2014), Avengers: Age of Ultron (2015), Avengers: Infinity War (2018), and its untitled sequel (2019), portrayed by Josh Brolin through voice and motion
capture. The character has appeared in various comic adaptations, including animated television series, arcade, and video games.
</item 47>

<item 48>
Batman v Superman: Dawn of Justice
Batman v Superman: Dawn of Justice is a 2016 American superhero film featuring the DC Comics characters Batman and Superman. It is the follow-up to 2013's Man
of Steel and the second installment in the DC Extended Universe (DCEU). The film is directed by Zack Snyder, written by Chris Terrio and David S. Goyer, and
features an ensemble cast that includes Ben Affleck, Henry Cavill, Amy Adams, Jesse Eisenberg, Diane Lane, Laurence Fishburne, Jeremy Irons, Holly Hunter, and
Gal Gadot. Batman v Superman: Dawn of Justice is the first live-action film to feature Batman and Superman together, as well as the first live-action cinematic
portrayal of Wonder Woman. In the film, criminal mastermind Lex Luthor manipulates Batman into a preemptive battle with Superman, whom Luthor is obsessed with.
</item 48>

<item 49>
Batman (comic book)
Batman is an ongoing American comic book series featuring the DC Comics hero of the same name. The character first appeared in Detective Comics # 27 (cover
dated May 1939). Batman proved to be so popular that a self - titled ongoing comic book series began publication with a cover date of Spring 1940. It was first
advertised in early April 1940, one month after the first appearance of his new sidekick, Robin, the Boy Wonder.
</item 49>

<item 50>
Black Widow (Natasha Romanova)
Scarlett Johansson portrayed the character in the films Iron Man 2 (2010), The Avengers (2012), Captain America: The Winter Soldier (2014), Avengers: Age of
Ultron (2015), Captain America: Civil War (2016), Avengers: Infinity War (2018) and the Untitled Avengers film (2019) as a part of the Marvel Cinematic Universe
franchise.
</item 50>

<item 51>
Walker, Texas Ranger
Name Portrayed by Occupation Seasons Pilot 5 6 7 8 Cordell Walker Chuck Norris Texas Ranger Main James Trivette Clarence Gilyard Texas Ranger Main Alexandra
Cahill Sheree J. Wilson Assistant District Attorney Main CD Parker Gailard Sartain former Texas Ranger, bar owner Main Noble Willingham Main Raymond Firewalker
Floyd Westerman, Apesanahkwat Walker's uncle Main Guest Trent Malloy Jimmy Wlcek karate instructor, private detective Recurring Main Carlos Sandoval Marco
Sanchez police detective Recurring Main Francis Gage Judson Mills Texas Ranger Main Sydney Cooke Nia Peeples Texas Ranger Main
</item 51>

<item 52>
Scooby-Doo! The Mystery Begins
The live - action cast features Robbie Amell as Fred, Kate Melton as Daphne, Hayley Kiyoko as Velma and Nick Palatas as Shaggy. Scooby - Doo was created using
computer - generated imagery and his voice is provided by Frank Welker, who also was a cast member of the animated series, Scooby - Doo, Where Are You! and The
Scooby - Doo Show, providing the voice of Fred.
</item 52>

<item 53>
On Broadway (film)
On Broadway is an independent film, shot in Boston in May 2006, starring Joey McIntyre, Jill Flint, Eliza Dushku, Mike O'Malley, Robert Wahlberg, Amy Poehler
and Will Arnett.
</item 53>

<item 54>
Karl Urban
Karl - Heinz Urban (born 7 June 1972) is a New Zealand actor. He has played Julius Caesar and Cupid in Xena: Warrior Princess and Hercules: The Legendary
Journeys, Éomer in the second and third installments of Peter Jackson's The Lord of the Rings trilogy, Munder in Ghost Ship, Kirill in The Bourne Supremacy,
Black Hat in Priest, John Grimm in Doom, William Cooper in Red, Gavin in Pete's Dragon, Vincent in The Loft, Vaako in the second and third installments of the
Riddick film series, Dr. Leonard ``Bones ''McCoy in Star Trek, Star Trek Into Darkness and Star Trek Beyond, and Judge Dredd in Dredd. He won acclaim for his
performances in New Zealand films The Price of Milk and Out of the Blue. He also played the main character John Kennex in the short - lived television series
Almost Human. He plays Skurge in the 2017 Marvel Studios film Thor: Ragnarok.
</item 54>

<item 55>
Bianca Lawson
In 2009, Lawson was cast as Shawna in The Secret Life of the American Teenager. That same year, she was cast in the CW television series The Vampire Diaries, as
witch Emily Bennett. In December 2009, she was cast as Maya St. Germain in the ABC Family series Pretty Little Liars, based on the book series by Sara Shepard.
She appeared in that show from June 2010 through August 2012. Since 2012, she has had a recurring role as Ms. Morell in the MTV television series Teen Wolf,
based on the original film from 1985. In 2014, Lawson had a recurring role as Eva in Witches of East End. In 2015, she was cast as series regular Talia Freeman
in season three of Rogue.
</item 55>

<item 56>
The Thundermans
The series revolves around the Thundermans, a family with superpowers who try to live normal lives in the fictional town of Hiddenville. Phoebe dreams of being
a superhero and using her powers for good, while her twin brother Max wants to be the next big supervillain and use his powers for evil. Parents Hank and Barb
attempt to live normal lives and not use their superpowers - albeit not very successfully - while Nora and Billy enjoy using theirs whenever possible. A former
supervillain named Dr. Colosso has been transmogrified into a rabbit and lives in Max's lair in the basement, offering him advice on becoming a villain.
</item 56>

<item 57>
John Bell (Scottish actor)
John Bell (born October 20, 1997) is a Scottish actor who played Bain in two installments of the Hobbit film series, Angus in Battleship, Helius in Wrath of the
Titans and as Toby Coleman in Tracy Beaker Returns.
</item 57>

<item 58>
Joe Chill
In Batman's origin story, Joe Chill is the Gotham City mugger who murders young Bruce Wayne's parents, Dr. Thomas Wayne and Martha Wayne. The murder traumatizes
Bruce, and he swears to avenge their deaths by fighting crime as the vigilante Batman.
</item 58>

<item 59>
Batman (Terry McGinnis)
However, as the Justice League Unlimited episode ``Epilogue ''reveals, Terry ultimately grows into full acceptance of his role as Batman, and somewhere along
the line discloses his secret to Dana. Despite knowing his secret, Dana shows to have accepted his double life and is willing to be with him, even if her safety
is threatened. She is also frustrated with the fact that they have been dating for years and have not married. Although it takes him some time to get over his
fears for her safety in the event that his identity is ever compromised, the episode ends with Terry planning to propose to her.
</item 59>

<item 60>
Ultimate Adventures
Ultimate Adventures was a six-issue comic book, written by Ron Zimmerman and drawn by Duncan Fegredo, and published by Marvel Comics. It starred Hawk-Owl and
Woody, two characters who were purposefully designed as blatant parodies of Batman and Robin. At the time of its publication, it was the only Ultimate title to
introduce characters who were not explicitly based on pre-existing Marvel characters. ("Ultimate Spider-Man" followed suit with Geldoff and the series "Ultimate
X-Men" has since added the characters of Syndicate and Magician.)
</item 60>

<item 61>
Ralph Breaks the Internet
Jane Lynch as Sergeant Tamora Jean Calhoun, the lead character of Hero's Duty and Fix - It Felix Jr.'s wife.
</item 61>

<item 62>
Richard Armitage (actor)
Richard Crispin Armitage (born 22 August 1971) is an English film, television, theatre and voice actor. He received notice in the UK with his first leading role
as John Thornton in the British television programme North & South (2004). But it was his role as dwarf prince and leader Thorin Oakenshield in Peter Jackson's
film trilogy adaptation of The Hobbit that first brought him international recognition. Other notable roles include John Proctor in Yaël Farber's stage
production of Arthur Miller's The Crucible, Francis Dolarhyde in the American TV series Hannibal, Lucas North in the British TV drama Spooks, John Porter in the
British TV drama Strike Back, and Guy of Gisborne in the British TV drama Robin Hood. He more recently voiced Trevor Belmont in the Netflix adaptation of
Castlevania.
</item 62>

<item 63>
Ian Holm
Holm raised his profile in 1997 with two prominent roles, as the stressed but gentle priest Vito Cornelius in The Fifth Element and the tormented plaintiff's
lawyer in The Sweet Hereafter. In 2001 he starred in From Hell as the physician Sir William Withey Gull. The same year he appeared as Bilbo Baggins in the
blockbuster film The Lord of the Rings: The Fellowship of the Ring, having previously played Bilbo's nephew Frodo Baggins in a 1981 BBC Radio adaptation of The
Lord of the Rings. He reappeared in the trilogy in The Lord of the Rings: The Return of the King (2003), for which he shared a SAG award for Outstanding
Performance by a Cast in a Motion Picture. He reprised his role as the elder Bilbo Baggins in the movie The Hobbit: An Unexpected Journey and The Hobbit: The
Battle of the Five Armies.
</item 63>

<item 64>
Damian Wayne
Having grown up in a laboratory, Damian Wayne as a pre-adolescent is left by his mother in the care of his father, who had been unaware of his son's existence.
He is violent and self - important and was trained by the League of Assassins, learning to kill at a young age, which troubles the relationship with his father,
who refuses to kill. However, the Dark Knight does care for his lost progeny. After the events of Batman R.I.P. and Batman: Battle for the Cowl, he takes the
role of Robin at ten years of age, becoming the fifth person to use the Robin persona. He first worked with Dick Grayson before going to work alongside his
father, upon the original's return to the role of Batman. He continued to serve as Robin until 2013's Batman, Inc. # 8, in which he is killed by the Heretic, an
agent of his mother and his own artificially - aged clone. In 2014's Batman and Robin vol. 2, # 37, Batman resurrects Damian Wayne.
</item 64>

<item 65>
Jareb Dauplaise
Jareb Dauplaise (born March 18, 1979) is an American actor. He played Wayne in "The Suite Life of Zack & Cody". He has also appeared in a commercial for the
restaurant El Pollo Loco. Dauplaise stars in the film "The Prankster", playing Blotto.
</item 65>

<item 66>
Nothing Suits Me Like a Suit
"Nothing Suits Me Like a Suit" is a song performed by Neil Patrick Harris and the cast of the comedy series "How I Met Your Mother" from the 100th episode
"Girls Versus Suits". Carter Bays and Craig Thomas were nominated for the Primetime Emmy Award for Outstanding Original Music and Lyrics for writing the song.
</item 66>

<item 67>
A (Pretty Little Liars)
After the revelation of Mona Vanderwaal as the first and original ``A '', she began receiving visits from someone, known as Red Coat, who offered her a
partnership and together they built up the`` A-Team''. The team had many members but disbanded after the season three finale and Big A began working with a
single ally. The identity of the second ``A '', Red Coat, and the leader of the`` A-Team'' was revealed to be CeCe Drake, while her ally that donned the Black
Widow and other Red Coat disguise was revealed to be Sara Harvey. Five years later, a new mysterious entity arises and begins using Emojis to communicate but
later baptizes themselves as ``A.D. '', while the Liars refer to the anonymous figure as Uber A. Then, in the Series Finale,`` A.D.'' reveals themselves to be
Alex Drake, the twin sister of Spencer.
</item 67>

<item 68>
Secret of the Wings
Mae Whitman as Tinker Bell, a tinker fairy and Periwinkle's twin sister. Lucy Hale as Periwinkle, a frost fairy and Tinker Bell's twin sister. Timothy Dalton as
Lord Milori, the lord of the Winter Woods and Queen Clarion's love interest. Jeff Bennett as Dewey, a frost fairy. Lucy Liu as Silvermist, a water fairy. Raven
- Symone as Iridessa, a light fairy. Megan Hilty as Rosetta, a garden fairy. Pamela Adlon as Vidia, a fast - flying fairy. Angela Bartys as Fawn, an animal
fairy. Matt Lanter as Sled, a frost fairy and Rosetta's love interest. Debby Ryan as Spike, a frost fairy and Periwinkle's best friend. Grey DeLisle as Gliss, a
frost fairy and Periwinkle's secondary best friend. Rob Paulsen as Bobble, a wispy tinker fairy with large glasses and Clank's best friend. Jeff Bennett as
Clank, a large tinker fairy.
</item 68>

<item 69>
Iron Man 3
Iron Man 3 (stylized onscreen as Iron Man Three) is a 2013 American superhero film based on the Marvel Comics character Iron Man, produced by Marvel Studios and
distributed by Walt Disney Studios Motion Pictures. It is the sequel to 2008's Iron Man and 2010's Iron Man 2, and the seventh film in the Marvel Cinematic
Universe (MCU). The film was directed by Shane Black from a screenplay he co-wrote with Drew Pearce, and stars Robert Downey Jr. as Tony Stark / Iron Man,
alongside Gwyneth Paltrow, Don Cheadle, Guy Pearce, Rebecca Hall, Stephanie Szostak, James Badge Dale, Jon Favreau, and Ben Kingsley. In Iron Man 3, Tony Stark
deals with posttraumatic stress disorder caused by the events of The Avengers, while investigating a string of terrorist attacks led by the mysterious Mandarin,
and comes into a conflict with an old enemy: Aldrich Killian.
</item 69>

<item 70>
Gary Oldman
He also played a lead role in Catherine Hardwicke's Red Riding Hood. Oldman voiced the role of villain Lord Shen and was nominated for an Annie Award for his
performance in Kung Fu Panda 2.
</item 70>

<item 71>
Howl's Moving Castle (film)
Character Japanese English (Disney Release) Sophie (Sofî) (young) Chieko Baisho Emily Mortimer Sophie (old) Jean Simmons Howl (Hauru) Takuya Kimura Christian
Bale Witch of the Waste (Arechi No Majo) Akihiro Miwa Lauren Bacall Calcifer (Karushifā) Tatsuya Gashūin Billy Crystal Markl (Marukuru) Ryūnosuke Kamiki Josh
Hutcherson Madame Suliman (Sariman) Haruko Kato Blythe Danner Lettie Yayoi Kazuki Jena Malone Honey Mayuno Yasokawa Mari Devon Prince Justin / Turnip Head
(Kakashi No Kabu) Yō Ōizumi Crispin Freeman Madge Rio Kanno Liliana Mumy King of Ingary (Kokuō) Akio Ōtsuka Mark Silverman Hin Daijirō Harada Frank Welker
</item 71>

<item 72>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Matt Berry as the voice of Bubbles, a time - traveling dolphin Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as
the voice of Perch Perkins and other fish characters Nolan North as the voice of Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as
the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 72>

<item 73>
The Book of Eli
Denzel Washington as Eli Gary Oldman as Carnegie Mila Kunis as Solara Ray Stevenson as Redridge Jennifer Beals as Claudia Evan Jones as Martz Joe Pingue as Hoyt
Frances de la Tour as Martha Michael Gambon as George Tom Waits as Engineer Chris Browning as Hijack Leader Malcolm McDowell as Lombardi (uncredited)
</item 73>

<item 74>
Harley Quinn Smith
Smith made her acting debut in her father's film Jay and Silent Bob Strike Back, by portraying the elder Smith's usual character, Silent Bob, as a child. In
2004, she had an uncredited cameo as Tracy Colelli in the drama film Jersey Girl and two years later in the comedy film Clerks II. In 2014, she had a small role
in the thriller film Tusk, a role she reprised in 2016's Yoga Hosers. In January 2016, it was announced that Smith will play her father's character's daughter
in the half - hour comedy Hollyweed.
</item 74>

<item 75>
Batman: Arkham City
Freeze, who had been developing a cure but has since been kidnapped by the Penguin. Tracking Penguin to the Cyrus Pinkney National History Institute, Batman
defeats his forces, his imprisoned monster Solomon Grundy, and ultimately the Penguin himself, before liberating Mr. Freeze.Freeze tells Batman that he has
created a cure, but it is rendered useless via instability. Batman deduces that the restorative properties of Ra's al Ghul's blood can complete the cure and
tracks one of his assassins to his underground lair, leading Batman into a confrontation with Ra's and his daughter Talia, Batman's former lover. With Ra's al
Ghul's blood, Freeze is able to develop an antidote, but it is stolen by Harley Quinn before Batman can use it. When Batman returns to the Joker, he finds his
health has been restored.
</item 75>

<item 76>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil
War (2016). He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's
film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the
World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 76>

<item 77>
Hank Voight
In ``Start Digging '', Hank is offered a meritorious promotion to Lieutenant by Commander Emma Crowley (Barbara Eve Harris) and the CPD brass as part of the new
Chicago Police Superintendent's reorganization of the department that includes getting officers like him off the streets. However, before Hank could either
accept or decline the promotion, his son Justin was assaulted and later died of his injuries, causing Hank to go on a revenge mission using whatever means
necessary to find Justin's murderer. He takes the murderer to the silos, he makes him dig a hole and then kills him.
</item 77>

<item 78>
Every Secret Thing (film)
Every Secret Thing is a 2014 American crime film directed by Amy J. Berg and written by Nicole Holofcener, based on a 2004 novel of the same name written by
Laura Lippman. The film stars Diane Lane, Elizabeth Banks, Dakota Fanning, Danielle Macdonald, and Nate Parker, and is notable for being Academy Award-winning
actress Frances McDormand's debut as producer. The film was released theatrically on May 15, 2015 and on home video on August 4, 2015.
</item 78>

<item 79>
Black Widow (Natasha Romanova)
Feige indicated interest in doing a solo Black Widow film in September 2010 and in February 2014, development work had begun on it, with Jac Schaeffer hired in
January 2018 to write the script. That July, Cate Shortland was hired to direct. Previously, director Neil Marshall had expressed interest in directing the
film. Black Widow appears in the 2013 direct - to - video anime film Iron Man: Rise of Technovore, voiced by Clare Grant. Black Widow teams up with The Punisher
in the anime film Avengers Confidential: Black Widow & Punisher, voiced by Jennifer Carpenter.
</item 79>

<item 80>
Wayne Dehart
Wayne Dehart is an American actor of film and television who has been onscreen since the 1980s. He has appeared in such films as "RoboCop 2", "A Perfect World"
and "Looper" and such television programs as "Walker, Texas Ranger", "Prison Break" and "Breaking Bad" (episode "Blood Money").
</item 80>

<item 81>
The Darkest Minds
Amandla Stenberg as Ruby Daly, a teenager with the ability to get into people's minds who escapes from her government camp and finds a group of runaways looking
for East River. Lidya Jewett as Young Ruby Harris Dickinson as Liam Stewart, a kid with telekinesis in the group of runaways. Ruby's love interest. Skylan
Brooks as Chubs, a kid with super intelligence in the group of runaways. Miya Cech as Suzume ``Zu '', a kid with electrokinesis in the group of runaways.
Patrick Gibson as Clancy Gray, the president's son, who, like Ruby, has the power of getting into people's minds. Mandy Moore as Dr. Cate Connor, a doctor and
member of a group fighting against the government Gwendoline Christie as Lady Jane, a bounty hunter of superpowered teens who escape from the camp Golden Brooks
as Molly Daly, Ruby's mother and Paul's wife Wallace Langham as Dr. Viceroy Mark O'Brien as Rob Meadows Bradley Whitford as President Gray, Clancy's father
</item 81>

<item 82>
Death Note (2017 film)
Nat Wolff as Light Turner / ``Kira '': A high - school student who discovers the titular`` Death Note'' and uses it to kill criminals by writing their names and
causes of death, and thus, alongside Mia Sutton, becoming the world - famous serial killer known as ``Kira '', while praised by law enforcement.
</item 82>

<item 83>
List of The Blacklist characters
Brian Dennehy as Dominic Wilkinson, Katarina's father and Liz's birth grandfather who blamed Reddington. He tasked Dom in hiding a box containing a key for an
island off the coast of Brunei. Red explained he was trying to avoid coming back to Dom after the first time because of both the war with Kaplan and his need to
protect Dom. He tells Dom that if he does n't return alive and Kaplan kills him, Red asks Dom to find Liz and tell the truth about him being her grandfather. In
``The Invisible Hand '', after Liz questions him about his involvement as a Soviet spy, he calls Red to inform him that she is getting closer to the truth and
that he needs to tell her soon.
</item 83>

<item 84>
John Schneider (screen actor)
John Richard Schneider (born April 8, 1960) is an American actor and country music singer. He is best known for his portrayal of Beauregard ``Bo ''Duke in the
American television action / comedy series The Dukes of Hazzard, (opposite Tom Wopat, Catherine Bach and James Best), Jonathan Kent in the 2001 -- 11 TV series
Smallville (an adaptation of Superman), and James`` Jim'' Cryer on the television series The Haves and the Have Nots, created by Tyler Perry.
</item 84>

<item 85>
Black Widow (Natasha Romanova)
In 2004, Lionsgate Entertainment announced that a Black Widow motion picture, featuring the Natasha Romanova version, was in the script stage by screenwriter -
director David Hayter. Lionsgate subsequently dropped the project. The Ultimate version of Black Widow appears in the Ultimate Avengers animated direct - to -
video movie and its sequel, Ultimate Avengers 2, voiced by Olivia d'Abo. Scarlett Johansson portrays Natasha Romanoff / Black Widow in the Marvel Cinematic
Universe, beginning in 2010. Johansson made her debut appearance in Iron Man 2. She was cast after a scheduling conflict forced Emily Blunt to drop out of the
part. Johansson reprised the role in The Avengers (2012), Captain America: The Winter Soldier (2014), Avengers: Age of Ultron (2015), Captain America: Civil War
(2016), Avengers: Infinity War (2018) and will do so again for Infinity War's untitled 2019 sequel.
</item 85>

<item 86>
Danny Jacobs (actor)
``Afro Circus / I Like to Move It, ''performing as King Julien XIII's singing voice, along with Marty (Chris Rock) (2012)
</item 86>

<item 87>
Two-Face
The character has been featured in various media adaptations, such as feature films, television series and video games. For example, Two - Face has been voiced
by Richard Moll in the DC animated universe, Troy Baker in the Batman: Arkham series, Billy Dee Williams in The Lego Batman Movie, and William Shatner in Batman
vs. Two - Face. His live - action portrayals include Billy Dee Williams and Tommy Lee Jones in the Batman film series, Aaron Eckhart in The Dark Knight, and
Nicholas D'Agosto in the television series Gotham. In 2009, Two - Face was ranked # 12 on IGN's list of the Top 100 Comic Book Villains of All Time.
</item 87>

<item 88>
Queen (band)
In September 2010, Brian May announced in a BBC interview that Sacha Baron Cohen was to play Mercury in a film of the same name. Time commented with approval on
his singing ability and visual similarity to Mercury. However, in July 2013, Baron Cohen dropped out of the role due to "creative differences" between him and
the surviving band members. In December 2013, it was announced that Ben Whishaw, best known for playing Q in the James Bond film Skyfall, had been chosen to
replace Cohen in the role of Mercury. The motion picture is being written by Peter Morgan, who had been nominated for Oscars for his screenplays The Queen and
Frost/Nixon. The film, which is being co-produced by Robert De Niro's TriBeCa Productions, will focus on Queen's formative years and the period leading up to
the celebrated performance at the 1985 Live Aid concert.
</item 88>

<item 89>
Alice in Wonderland (2010 film)
Helena Bonham Carter as The Red Queen. She is an amalgamation of two Carroll characters: the Red Queen and the Queen of Hearts. Her first name is a play on the
word irascible because she is easily irritated, obstreperous, impatient, and quick to anger. Bonham Carter's head was digitally increased to three times its
original size on screen. The character hates animals, and chooses to use them as servants and furniture. It is implied that the Red Queen beheaded her former
husband, the King. The actress took inspiration from her young daughter Nell, a toddler, stating that, ``The Red Queen is just like a toddler, because she's got
a big head and she's a tyrant. ''
</item 89>

<item 90>
Batman v Superman: Dawn of Justice
Batman v Superman: Dawn of Justice is a 2016 American superhero film featuring the DC Comics characters Batman and Superman. Directed by Zack Snyder and
distributed by Warner Bros. Pictures, the film is the second installment in the DC Extended Universe (DCEU) following 2013's Man of Steel. It was written by
Chris Terrio and David S. Goyer, and features an ensemble cast that includes Ben Affleck, Henry Cavill, Amy Adams, Jesse Eisenberg, Diane Lane, Laurence
Fishburne, Jeremy Irons, Holly Hunter and Gal Gadot. Batman v Superman: Dawn of Justice is the first live - action film to feature Batman and Superman together,
as well as the first live - action cinematic portrayal of Wonder Woman, Aquaman, Flash and Cyborg. In the film, criminal mastermind Lex Luthor manipulates
Batman into a preemptive battle with Superman, whom Luthor is obsessed with defeating.
</item 90>

<item 91>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' animated feature film The Lion King (1994). The character is voiced by Jeremy Irons while his
singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his singing voice. Subsequently,
Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in which he is voiced entirely by Cummings, and has a non
speaking role in The Lion King 11⁄2 as well as appearing in the Broadway musical adaptation of the film, in which the role of Scar was originated by John
Vickery.
</item 91>

<item 92>
Mr. Freeze
Mr. Freeze was played by George Sanders, Otto Preminger, and Eli Wallach in the original Batman television series, by Arnold Schwarzenegger in the 1997 film
Batman & Robin, and by Nathan Darrow on the TV series Gotham. He was voiced by Michael Ansara in Batman: The Animated Series, by Clancy Brown in The Batman, and
by Maurice LaMarche in the Batman: Arkham video game franchise. IGN's list of the Top 100 Comic Book Villains of All Time List ranked Mr. Freeze as # 67.
</item 92>

<item 93>
Batman
The Dark Knight is the nickname of the superhero Batman who appears in American comic books published by DC Comics. Batman was first referred to by the nickname
in Batman # 1 (Spring 1940), in a story written by Bill Finger.
</item 93>

<item 94>
I Will Not Bow
"I Will Not Bow" is the first single by American rock band Breaking Benjamin's 2009 album "Dear Agony". It was featured in the ending credits of the Bruce
Willis film "Surrogates". The song was not written specifically for the film, but according to drummer Chad Szeliga, "Ben sent a few songs to our record label,
Hollywood Records," which is owned by Disney, who then decided they "wanted a Breaking Benjamin song for this movie." The song was also being used heavily on
MLB Network as lead-in and lead-out music during the 2010 MLB postseason.
</item 94>

<item 95>
Ant-Man (film)
Hayley Lovitt makes a nonspeaking cameo as Janet van Dyne / Wasp. Tom Kenny provides the voice of a toy rabbit that Scott gives to Cassie.
</item 95>

<item 96>
Clancy Brown
Clarence J. ``Clancy ''Brown III (born January 5, 1959) is an American actor and voice actor known for his roles as the Kurgan in the fantasy film Highlander
(1986), Captain Byron Hadley in the prison drama film The Shawshank Redemption (1994) and Brother Justin Crowe in the television series Carnivàle (2003 --
2005). Brown has also provided his voice to many films, television series, and video games, including Lex Luthor in various media, Doctor Neo Cortex in the
Crash Bandicoot video game series, and Mr. Krabs in the animated series SpongeBob SquarePants.
</item 96>

<item 97>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015) and Captain America: Civil War
(2016), for which he garnered praise. He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and
director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and
Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 97>

<item 98>
Batman v Superman: Dawn of Justice
Batman v Superman: Dawn of Justice is a 2016 American superhero film featuring the DC Comics characters Batman and Superman. Directed by Zack Snyder, it is the
second installment in the DC Extended Universe (DCEU), following 2013's Man of Steel. It was written by Chris Terrio and David S. Goyer, and features an
ensemble cast that includes Ben Affleck, Henry Cavill, Amy Adams, Jesse Eisenberg, Diane Lane, Laurence Fishburne, Jeremy Irons, Holly Hunter, and Gal Gadot.
Batman v Superman: Dawn of Justice is the first live - action film to feature Batman and Superman together, as well as the first live - action cinematic
portrayal of Wonder Woman. In the film, criminal mastermind Lex Luthor (Eisenberg) manipulates Batman (Affleck) into a preemptive battle with Superman (Cavill),
who Luthor is obsessed with defeating.
</item 98>

<item 99>
Gary Oldman
In 2004, Oldman returned to prominence when he landed a significant role in the Harry Potter film series, playing Harry Potter's godfather Sirius Black. The
following year, he starred as James Gordon in Christopher Nolan's commercially and critically successful Batman Begins, a role that he reprised in the even more
successful sequel The Dark Knight (2008) and once more in the conclusion, The Dark Knight Rises (2012). Prominent film critic Mark Kermode, in reviewing The
Dark Knight, downplayed claims that Heath Ledger's Joker was the highlight of the film, saying, ``the best performance in the film, by a mile, is Gary
Oldman's... it would be lovely to see him get a (n Academy Award) nomination because actually, he's the guy who gets kind of overlooked in all of this. ''Oldman
co-starred with Jim Carrey in the 2009 version of A Christmas Carol in which Oldman played three roles. He had a starring role in David Goyer's supernatural
thriller The Unborn, released in 2009. In 2010, Oldman co-starred with Denzel Washington in The Book of Eli.
</item 99>

<item 100>
The Wiz (film)
Diana Ross as Dorothy Michael Jackson as Scarecrow Nipsey Russell as Tin Man Ted Ross as Cowardly Lion Richard Pryor as Herman Smith / The Wiz Lena Horne as
Glinda the Good Witch of the South Mabel King as Evillene / The Wicked Witch of the West Thelma Carpenter as Freida Winzer / Miss One Theresa Merritt as Shelby
Gale / Aunt Em Stanley Greene as Uncle Henry Clinton Jackson as Green Footman # 1 Johnny Brown as Aunt Em's Party
</item 100>
=== END ITEM id=c8679c68ed040a36 ===
