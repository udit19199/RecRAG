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

=== ITEM id=091f3b0442a689b3 ===
Gold sentences and facts:
Sentence 0: BULLET::::- Cosmic Boy, along with Saturn Girl and Lightning Lad, made his live-action debut in the eleventh episode of the eighth season of the CW series "Smallville", portrayed by actor Ryan Kennedy. In the episode, Rokk is seen as the silent leader type. The most determined of the group, Rokk comes the closest to killing Chloe Sullivan, only to be stopped by Clark Kent, who informs Rokk that any Legion inspired by him should never resort to murder. When the group does defeat Brainiac by extracting him from Chloe - Rokk playing a crucial role as he magnetically extracts the particles of Brainiac from her body - Rokk changes the Legion rules accordingly. Just before he leaves, Rokk warns Clark of the days ahead, telling him to be careful. Though mainly referred to as Rokk, Lightning Lad calls him "Cos" at one point in the episode. He later returns in the season finale to give Clark a new Legion ring after his was destroyed in "Infamous" and warns him that nothing can stop Doomsday from killing him. He gives Clark the ring and tells him to send Doomsday to the future, as the Legion is prepared to fight him there.
  Fact 0.0: Cosmic Boy, along with Saturn Girl and Lightning Lad, made his live-action debut in the eleventh episode of the eighth season of the CW series "Smallville".
  Fact 0.1: Cosmic Boy (Rokk) was portrayed by actor Ryan Kennedy in Smallville.
  Fact 0.2: In the episode, Rokk is seen as the silent leader type.
  Fact 0.3: Rokk is the most determined of the group.
  Fact 0.4: Rokk comes the closest to killing Chloe Sullivan.
  Fact 0.5: Clark Kent stopped Rokk from killing Chloe Sullivan.
  Fact 0.6: Clark Kent informed Rokk that any Legion inspired by him should never resort to murder.
  Fact 0.7: The group defeats Brainiac by extracting him from Chloe.
  Fact 0.8: Rokk plays a crucial role in defeating Brainiac by magnetically extracting the particles of Brainiac from Chloe's body.
  Fact 0.9: Rokk changes the Legion rules accordingly.
  Fact 0.10: Just before he leaves, Rokk warns Clark of the days ahead and tells him to be careful.
  Fact 0.11: Lightning Lad calls Rokk "Cos" at one point in the episode.
  Fact 0.12: Rokk returns in the season finale to give Clark a new Legion ring.
  Fact 0.13: Clark's earlier Legion ring was destroyed in "Infamous".
  Fact 0.14: Rokk warns Clark that nothing can stop Doomsday from killing him.
  Fact 0.15: Rokk gives Clark the ring.
  Fact 0.16: Rokk tells Clark to send Doomsday to the future.
  Fact 0.17: The Legion is prepared to fight Doomsday in the future.
Sentence 1: Smallville is an American television series developed by writer-producers Alfred Gough and Miles Millar, based on the DC Comics character Superman created by Jerry Siegel and Joe Shuster. The series, initially broadcast by The WB, premiered on October 16, 2001. After "Smallville"s fifth season, The WB and UPN merged to form The CW, the series' later United States broadcaster. "Smallville", which ended its tenth and final season on May 13, 2011, follows Clark Kent (Tom Welling) in the fictional town of Smallville, Kansas, before he becomes known as Superman. The first four seasons focus on Clark and his friends in high school. After season five "Smallville" ventures into adult settings, eventually focusing on his career at the "Daily Planet" and introducing other DC comic-book superheroes and villains.
  Fact 1.0: Smallville is an American television series.
  Fact 1.1: Smallville was developed by writer-producers Alfred Gough and Miles Millar.
  Fact 1.2: Smallville is based on the DC Comics character Superman.
  Fact 1.3: Superman was created by Jerry Siegel and Joe Shuster.
  Fact 1.4: Smallville was initially broadcast by The WB.
  Fact 1.5: Smallville premiered on October 16, 2001.
  Fact 1.6: After Smallville's fifth season, The WB and UPN merged to form The CW.
  Fact 1.7: The CW is the series' later United States broadcaster.
  Fact 1.8: Smallville ended its tenth and final season on May 13, 2011.
  Fact 1.9: Smallville follows Clark Kent (Tom Welling) in the fictional town of Smallville, Kansas, before he becomes known as Superman.
  Fact 1.10: The first four seasons focus on Clark and his friends in high school.
  Fact 1.11: After season five, Smallville ventures into adult settings.
  Fact 1.12: After season five, Smallville eventually focuses on Clark's career at the Daily Planet.
  Fact 1.13: After season five, Smallville introduces other DC comic-book superheroes and villains.

Retrieved items:
<item 1>
Bakor Patel
Bakor Patel is children's literature character created by Hariprasad Vyas for funny animal stories published by "Gandiv", a children's biweekly in Gujarati
language published by Gandiv Sahitya Mandir, Surat, Gujarat, India. The humorous stories about Bakor Patel written by Vyas which first appeared in 1936 and
continued till 1955. The stories include other anthropomorphic characters including his wife, Shakri Patlani. The stories were accompanied with an illustration
and title printed in typical typography which were drawn by two Surat based artist brothers, Tansukh and Mansukh. The character became the icon of Gujarati
children's literature and was adapted into a children's play.
</item 1>

<item 2>
Joe Chill
In Batman's origin story, Joe Chill is the Gotham City mugger who murders young Bruce Wayne's parents, Dr. Thomas Wayne and Martha Wayne. The murder traumatizes
Bruce, and he swears to avenge their deaths by fighting crime as the vigilante Batman.
</item 2>

<item 3>
Mark Schultz (comics)
Mark Schultz (; born June 7, 1955) is an American writer and illustrator of books and comics. His most widely recognized work is his self-created and owned
comic book series, "Xenozoic Tales," about a post-apocalyptic world where dinosaurs and other prehistoric creatures coexist with humans. He is also the current
writer of the "Prince Valiant" comic strip.
</item 3>

<item 4>
Batman (comic book)
Batman is an ongoing American comic book series featuring the DC Comics hero of the same name. The character first appeared in Detective Comics # 27 (cover
dated May 1939). Batman proved to be so popular that a self - titled ongoing comic book series began publication with a cover date of Spring 1940. It was first
advertised in early April 1940, one month after the first appearance of his new sidekick, Robin, the Boy Wonder.
</item 4>

<item 5>
List of Charlie and the Chocolate Factory characters
The character was played by David Kelly in the 2005 film adaptation, Charlie and the Chocolate Factory. Veteran actor Gregory Peck was originally selected to
play the role, but he died in 2003 before filming began. This version of the character is written as more calm than the 1971 version. An original backstory to
Grandpa Joe's past was added to Tim Burton's film, wherein it is said that Joe worked for Wonka until the latter fired all his workers from his factory due to
constant corporate espionage by rival confectionery manufacturers. When he returns to the factory with Charlie for the tour, Wonka asks if he was a spy working
for a competing factory before he humbly welcomes him back.
</item 5>

<item 6>
Comics
Outside of these genealogies, comics theorists and historians have seen precedents for comics in the Lascaux cave paintings in France (some of which appear to
be chronological sequences of images), Egyptian hieroglyphs, Trajan's Column in Rome, the 11th-century Norman Bayeux Tapestry, the 1370 bois Protat woodcut, the
15th-century Ars moriendi and block books, Michelangelo's The Last Judgment in the Sistine Chapel, and William Hogarth's 17th-century sequential engravings,
amongst others.[b]
</item 6>

<item 7>
Darko Suvin
He is best known for several major works of criticism and literary history devoted to science fiction. He was editor of "Science-Fiction Studies" (later
respelled as "Science Fiction Studies") from 1973 to 1980. After his retirement from McGill in 1999, he has lived in Lucca, Italy. He is a Fellow of the Royal
Society of Canada (Academy of Humanities and Social Sciences).
</item 7>

<item 8>
Hollywood Nocturnes
Hollywood Nocturnes is a 1994 collection of short stories by James Ellroy. Like many of Ellroy's novels, the majority of the stories are set in 1940s and 1950s.
The collection was inspired by Ellroy's having seen the film Daddy-O and finding cosmic significance in the image of Dick Contino, whom Ellroy tracked down to
interview for the book. The first segment of the book, "Dick Contino's Blues," is a novella about Contino tracking down a serial killer while trying to repair
his public image after being labeled a draft-dodger. Several other stories resurrect deceased Ellroy protagonists, recalling major events in their lives as they
near death.
</item 8>

<item 9>
Damian Wayne
Having grown up in a laboratory, Damian Wayne as a pre-adolescent is left by his mother in the care of his father, who had been unaware of his son's existence.
He is violent and self - important and was trained by the League of Assassins, learning to kill at a young age, which troubles the relationship with his father,
who refuses to kill. However, the Dark Knight does care for his lost progeny. After the events of Batman R.I.P. and Batman: Battle for the Cowl, he takes the
role of Robin at ten years of age, becoming the fifth person to use the Robin persona. He first worked with Dick Grayson before going to work alongside his
father, upon the original's return to the role of Batman. He continued to serve as Robin until 2013's Batman, Inc. # 8, in which he is killed by the Heretic, an
agent of his mother and his own artificially - aged clone. In 2014's Batman and Robin vol. 2, # 37, Batman resurrects Damian Wayne.
</item 9>

<item 10>
Captain America: Civil War
In 1991, the brainwashed super-soldier James ``Bucky ''Barnes is dispatched from a Hydra base in Siberia to intercept an automobile carrying a case of
super-soldier serum. In the present day, approximately one year after Ultron's defeat in the nation of Sokovia at the hands of the Avengers, Steve Rogers,
Natasha Romanoff, Sam Wilson, and Wanda Maximoff stop Brock Rumlow from stealing a biological weapon from a lab in Lagos. Rumlow blows himself up, hoping to
kill Rogers. When Maximoff throws the explosion into the sky with telekinesis, it damages a nearby building, killing several Wakandan humanitarian workers.
</item 10>

<item 11>
Black God, White Devil
Black God, White Devil (; literally, God and the Devil in the Land of the Sun) is a 1964 Brazilian film directed and written by Glauber Rocha. The film stars
Othon Bastos, Maurício do Valle, Yoná Magalhães, and Geraldo Del Rey. It belongs to the Cinema Novo movement, addressing the socio-political problems of 1960s
Brazil. The film was released on DVD in North America for the first time by Koch-Lorber Films.
</item 11>

<item 12>
Ivor Cutler
In 2014 a new play, "The Beautiful Cosmos of Ivor Cutler", a co-production by Vanishing Point and National Theatre of Scotland, was performed.
</item 12>

<item 13>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 13>

<item 14>
Robin (character)
Robin is the name of several fictional superheroes appearing in American comic books published by DC Comics. The character was originally created by Bob Kane,
Bill Finger, and Jerry Robinson, to serve as a junior counterpart to the superhero Batman. The character's first incarnation, Dick Grayson, debuted in Detective
Comics # 38 (April 1940). Conceived as a way to attract young readership, Robin garnered overwhelmingly positive critical reception, doubling the sales of the
Batman titles. The early adventures of Robin included Star Spangled Comics # 65 -- 130 (1947 -- 1952), which was the character's first solo feature. Robin made
regular appearances in Batman related comic books and other DC Comics publications from 1940 through the early 1980s until the character set aside the Robin
identity and became the independent superhero Nightwing. The team of Batman and Robin has commonly been referred to as the Caped Crusaders or Dynamic Duo.
</item 14>

<item 15>
Theme from The Greatest American Hero (Believe It or Not)
``Believe It or Not ''is a song composed by Mike Post (music) and Stephen Geyer (lyrics) and sung by American singer Joey Scarbury. It serves as the theme song
for the television series The Greatest American Hero. The track was later included on Scarbury's 1981 debut album America's Greatest Hero.
</item 15>

<item 16>
Superman
Superman debuted as the cover feature of the anthology Action Comics # 1 (cover - dated June 1938 and published on April 18, 1938). The series was an immediate
success, and reader feedback showed it was because of the Superman character. In June 1939, Detective Comics began a sister series, Superman, dedicated
exclusively to the character. Action Comics eventually became dedicated to Superman stories too, and both it and Superman have been published without
interruption since 1938 (ignoring changes to the titles and numbering). A large number of other series and miniseries have been published as well. Superman has
also appeared as a regular or semi-regular character in a number of superhero team series, such as Justice League of America and World's Finest Comics, and in
spin - off series such as Supergirl. Sales of Action Comics and Superman declined steadily from the 1950s, but rose again starting in 1987. Superman # 75 (Nov
1992) sold over 6 million copies, making it the best - selling issue of a comic book of all time, thanks to a media sensation over the possibly permanent death
of the character in that issue.
</item 16>

<item 17>
Victor Heck
Victor Heck (born David Nordhaus, July 20, 1967 in St. Louis, Missouri) is an American editor and horror fiction author whose novels and short stories are
published under his pen name. He is the former owner/operator of DarkTales Publications. In 1999, Heck’s "The Asylum Volume 1: The Psycho Ward" was nominated
for the British Fantasy Award for Best Anthology.
</item 17>

<item 18>
Marvel Comics
While no other Timely character would achieve the success of these "big three", some notable heroes—many of which continue to appear in modern-day retcon
appearances and flashbacks—include the Whizzer, Miss America, the Destroyer, the original Vision, and the Angel. Timely also published one of humor cartoonist
Basil Wolverton's best-known features, "Powerhouse Pepper", as well as a line of children's funny-animal comics featuring popular characters like Super Rabbit
and the duo Ziggy Pig and Silly Seal.
</item 18>

<item 19>
Superman
Sales declined from that point on. In February 2016, Action Comics sold just over 31,000 copies. The comic books are today considered a niche aspect of the
Superman franchise due to low readership.
</item 19>

<item 20>
David Copperfield (illusionist)
Copperfield also played the character The Magician in the 1980s horror film Terror Train and had an uncredited appearance in the 1994 film Prêt - à - Porter.
Most of his media appearances have been through television specials and guest spots on television programs. His illusions have included the disappearance of a
Learjet (1981), the vanishing and reappearance of the Statue of Liberty (1983), levitating over the Grand Canyon (1984), walking through the Great Wall of China
(1986), escaping from Alcatraz prison (1987), the disappearance of an Orient Express dining car (1991) and flying on stage for several minutes (1992).
</item 20>

<item 21>
The Maxx
The Maxx is an American comic book series created by Sam Kieth in 1993 and originally published monthly by Image Comics, then collected in trade paperback by DC
Comic's Wildstorm imprint. Starting in November 2013, it has been republished by IDW with new colors and improved scans of the original artwork by Sam Kieth and
Jim Sinclair. The comic book, starring an eponymous purple hero, spawned an animated series on MTV. The first appearance of The Maxx was in "Primer" #5,
published by .
</item 21>

<item 22>
Naked Dave
Naked Dave (The Naked Dave Project) refers to a series of paintings created by Laura Molina, inspired by her relationship with the late illustrator and
Rocketeer creator, Dave Stevens (1955-2008). A five-month-long relationship between the artists ended in early December, 1978 after she miscarried their child
at eleven weeks. Molina started the series in 1993 after an attempted reconciliation initiated by Stevens failed to settle things between them.
</item 22>

<item 23>
Two-Face
The character has been featured in various media adaptations, such as feature films, television series and video games. For example, Two - Face has been voiced
by Richard Moll in the DC animated universe, Troy Baker in the Batman: Arkham series, Billy Dee Williams in The Lego Batman Movie, and William Shatner in Batman
vs. Two - Face. His live - action portrayals include Billy Dee Williams and Tommy Lee Jones in the Batman film series, Aaron Eckhart in The Dark Knight, and
Nicholas D'Agosto in the television series Gotham. In 2009, Two - Face was ranked # 12 on IGN's list of the Top 100 Comic Book Villains of All Time.
</item 23>

<item 24>
Tundra Publishing
Tundra Publishing was a Northampton, Massachusetts-based comic book publisher founded by Kevin Eastman in 1990. The company was founded to provide a venue for
adventurous, creator-owned work by talented cartoonists and illustrators. Its publications were noted in the trade for their high production values, including
glossy paper stock, full-color printing, and square binding. Tundra was one of the earlier creator-owned companies, before the formation of Image Comics and
Dark Horse Comics' Legends imprint.
</item 24>

<item 25>
Mr. Freeze
Mr. Freeze was played by George Sanders, Otto Preminger, and Eli Wallach in the original Batman television series, by Arnold Schwarzenegger in the 1997 film
Batman & Robin, and by Nathan Darrow on the TV series Gotham. He was voiced by Michael Ansara in Batman: The Animated Series, by Clancy Brown in The Batman, and
by Maurice LaMarche in the Batman: Arkham video game franchise. IGN's list of the Top 100 Comic Book Villains of All Time List ranked Mr. Freeze as # 67.
</item 25>

<item 26>
Big Chuck and Lil' John
Charles "Big Chuck" Schodowski (born June 28, 1934) and "Lil' John" Rinaldi (born January 20, 1946) – together commonly known as Big Chuck and Lil' John – are a
duo of entertainers who served as late-night horror hosts of The Big Chuck and Lil' John Show on television station WJW in Cleveland, Ohio from 1979 to 2007. In
addition to hosting a movie with a live audience, they also performed original sketch comedy routines. At the end of each sketch was a very distinctive laugh
(see external links section below) voiced by comedian/actor Jay Lawrence, who was a disc jockey for KYW radio in Cleveland during the early 1960s.
</item 26>

<item 27>
Tintin and the Golden Fleece
Tintin and the Golden Fleece (in the original French, "Tintin et le Mystère de La Toison d'or", meaning "Tintin and the Mystery of the Golden Fleece") is a film
first released in France on 6 December 1961. Featuring characters from "The Adventures of Tintin" comic book series written and drawn by the Belgian
writer-artist Hergé, it was a live-action film with actors made-up to look like the characters and featured an original storyline not based on any of the books.
</item 27>

<item 28>
Guardians of the Galaxy (film)
Perlman began working on the screenplay in 2009. Producer Kevin Feige first publicly mentioned Guardians of the Galaxy as a potential film in 2010 and Marvel
Studios announced it was in active development at the San Diego Comic - Con International in July 2012. Gunn was hired to write and direct the film that
September. In February 2013, Pratt was hired to play Peter Quill / Star - Lord, and the supporting cast members were subsequently confirmed. Principal
photography began in July 2013 at Shepperton Studios in England, with filming continuing in London before wrapping up in October 2013. Post-production was
finished on July 7, 2014.
</item 28>

<item 29>
Olbers' paradox
In astrophysics and physical cosmology, Olbers' paradox, named after the German astronomer Heinrich Wilhelm Olbers (1758–1840), also known as the "dark night
sky paradox", is the argument that the darkness of the night sky conflicts with the assumption of an infinite and eternal static universe. The darkness of the
night sky is one of the pieces of evidence for a dynamic universe, such as the Big Bang model. In the hypothetical case that the universe is static, homogeneous
at a large scale, and populated by an infinite number of stars, then any line of sight from Earth must end at the (very bright) surface of a star and hence the
night sky should be completely illuminated and very bright. This contradicts the observed darkness and non-uniformity of the night.
</item 29>

<item 30>
Marvel Comics
A series of new editors-in-chief oversaw the company during another slow time for the industry. Once again, Marvel attempted to diversify, and with the updating
of the Comics Code achieved moderate to strong success with titles themed to horror (The Tomb of Dracula), martial arts, (Shang-Chi: Master of Kung Fu),
sword-and-sorcery (Conan the Barbarian, Red Sonja), satire (Howard the Duck) and science fiction (2001: A Space Odyssey, "Killraven" in Amazing Adventures,
Battlestar Galactica, Star Trek, and, late in the decade, the long-running Star Wars series). Some of these were published in larger-format black and white
magazines, under its Curtis Magazines imprint. Marvel was able to capitalize on its successful superhero comics of the previous decade by acquiring a new
newsstand distributor and greatly expanding its comics line. Marvel pulled ahead of rival DC Comics in 1972, during a time when the price and format of the
standard newsstand comic were in flux.
</item 30>

<item 31>
The Man-Eater
The Man-Eater is a short adventure novel by American writer Edgar Rice Burroughs, written in May 1915, originally as a movie treatment. His working title for
the piece was Ben, King of Beasts. "The Man-Eater" is one of Burrough's rarer works. It was first published as a serial in the "New York Evening World"
newspaper under the present title from November 15–20, 1915, but did not appear in book form in Burroughs' lifetime. The first book edition was issued by Lloyd
Arthur Eshbach's "Fantasy Press" fanzine in 1955; it then appeared in the collection "Beyond Thirty and The Man-Eater", published by Science-Fiction & Fantasy
Publications in 1957. It was reprinted in paperback (without the hyphen in the title) as "The Man Eater: Ben, King of Beasts" by Fantasy House in 1974.
</item 31>

<item 32>
The Last Sleep of Arthur in Avalon
The Last Sleep of Arthur in Avalon is a painting by Edward Burne-Jones, started in 1881. The massive painting measures 279 cm × 650 cm, and is widely considered
to be Burne-Jones's "magnum opus".
</item 32>

<item 33>
King Ezekiel
King Ezekiel is a fictional character from the comic book series The Walking Dead and the television series of the same name, where he is portrayed by Khary
Payton.
</item 33>

<item 34>
The Cube (film)
The Cube is an hour-long teleplay that aired on NBC's weekly anthology television show "NBC Experiment in Television" in 1969. The production was produced and
directed by puppeteer and filmmaker Jim Henson, and was one of several experiments with the live-action film medium which he conducted in the 1960s, before
focusing entirely on "The Muppets" and other puppet works. The screenplay was co-written by long-time Muppet writer Jerry Juhl.
</item 34>

<item 35>
Samuel L. Jackson
With Jackson's permission, his likeness was used for the Ultimate version of the Marvel Comics character Nick Fury. He has also played Fury in the Marvel
Cinematic Universe (MCU) films Iron Man (2008), Iron Man 2 (2010), Thor (2011), Captain America: The First Avenger (2011), The Avengers (2012), Captain America:
The Winter Soldier (2014), and Avengers: Age of Ultron (2015) as well as the TV show Marvel's Agents of S.H.I.E.L.D..
</item 35>

<item 36>
Wil Wheaton
Richard William Wheaton III (born July 29, 1972) is an American actor, blogger, voice actor and writer. He portrayed Wesley Crusher on the television series
Star Trek: The Next Generation, Gordie Lachance in the film Stand by Me, Joey Trotta in Toy Soldiers and Bennett Hoenicker in Flubber. Wheaton has also appeared
in recurring roles as Aqualad in Teen Titans, Cosmic Boy on the Legion of Super Heroes and Mike Morningstar / Darkstar in the Ben 10 universe. He has also
regularly appeared as a fictionalized version of himself on the CBS sitcom The Big Bang Theory and in the roles of Fawkes on The Guild, Colin Mason on Leverage
and Dr. Isaac Parrish on Eureka. Wheaton is also the host and co-creator of the YouTube board game show TableTop.
</item 36>

<item 37>
Ant-Man (film)
Additionally, John Slattery and Hayley Atwell reprise their roles as Howard Stark and Peggy Carter, respectively, from previous MCU media. Slattery stated that
his involvement in Ant - Man was ``not that much more ''than his participation in Iron Man 2, while Atwell described her appearance as being`` more of a
cameo''. Abby Ryder Fortson portrays Cassie, the daughter of Lang and Maggie; Gregg Turkington appears as Dale, the manager of a Baskin - Robbins store; and
Martin Donovan plays Mitchell Carson, a former member of S.H.I.E.L.D. who works for Hydra and looks to purchase the Yellowjacket technology. YouTuber Anna Akana
portrays a writer in Luis' story at the end of the film. Garrett Morris, who portrayed Ant - Man in a Saturday Night Live sketch, appears as a taxi driver. Ant
- Man co-creator Stan Lee makes a cameo appearance in the film as a bartender. Chris Evans and Sebastian Stan make uncredited appearances during the
post-credits scene as Steve Rogers / Captain America and Bucky Barnes / Winter Soldier, respectively.
</item 37>

<item 38>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015) and Captain America: Civil War
(2016), for which he garnered praise. He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and
director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and
Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 38>

<item 39>
Phantom Blot
The Phantom Blot is a fictional character featured in various media by The Walt Disney Company. He is an enemy of Mickey Mouse. He first appeared in the "Mickey
Mouse" comic strip adventure "Mickey Mouse Outwits the Phantom Blot" by Floyd Gottfredson, which was published in the form of daily strips from May 20 to
September 9, 1939.
</item 39>

<item 40>
Dog Star Man
Dog Star Man is a series of short experimental films, all directed by Stan Brakhage, featuring Jane Wodening. It was released during 1961 to 1964 and comprises
a prelude and four parts.
</item 40>

<item 41>
Juggernaut (comics)
Juggernaut (Cain Marko) is a fictional character appearing in American comic books published by Marvel Comics. The character, who first appeared in "X-Men" #12
(July 1965), was created by writer Stan Lee and artist/co-writer Jack Kirby. He is the stepbrother of Professor X.
</item 41>

<item 42>
Kröd Mändoon and the Flaming Sword of Fire
Kröd Mändoon and the Flaming Sword of Fire is a British-American comedic sword and sorcery series created by Peter A. Knight, co-produced by Hat Trick
Productions and Media Rights Capital for Comedy Central and BBC Two, which premiered on April 9, 2009 in the USA and on June 11 in the UK.
</item 42>

<item 43>
The Thinker
The Thinker () is a bronze sculpture by Auguste Rodin, usually placed on a stone pedestal. The work shows a nude male figure of heroic size sitting on a rock
with his chin resting on one hand as though deep in thought, often used as an image to represent philosophy. There are about 28 full-sized castings, in which
the figure is about 186 cm high, though not all were made during Rodin's lifetime and under his supervision. There are various other versions, as well, several
in plaster, and studies and posthumous castings exist in a range of sizes. Rodin first conceived the figure as part of his work "The Gates of Hell" commissioned
in 1880, but the first of the familiar monumental bronze castings did not appear until 1904.
</item 43>

<item 44>
Head of Christ
The Head of Christ, also called the Sallman Head, is a 1940 portrait painting of Jesus of Nazareth by American artist Warner Sallman (1892–1968). As an
extraordinarily successful work of Christian popular devotional art, it had been reproduced over half a billion times worldwide by the end of the 20th century.
Enlarged copies of the work have been made for churches, and small pocket or wallet-sized prayer cards bearing the image have been mass-produced for private
devotional use. The painting is said to have "become the basis for [the] visualization of Jesus" for "hundreds of millions" of people.
</item 44>

<item 45>
Vladimir Veksler
Veksler's family moved from Zhitomir to Moscow in 1915. In 1931 he graduated from the Moscow Power Engineering Institute. He began working at the Lebedev
Physical Institute in 1936, and became involved in particle detector development and the study of cosmic rays. He participated in a number of expeditions to the
Pamir Mountains and to Mount Elbrus, which were devoted to the study of cosmic ray composition. In 1944, he began working in the field of accelerator physics,
where he became famous for the invention of the microtron, and the development of the synchrotron in independence to Edwin McMillan, pursuing the development of
modern particle accelerators.
</item 45>

<item 46>
Cosmo's Cosmic Adventure
Cosmo's Cosmic Adventure: Forbidden Planet is a video game programmed by Todd Replogle and published by Apogee Software. It is a two-dimensional side-scrolling
platform game. Its working titles were "The Adventures of Zonk" and "Cosmo Kid from Space", but Stephen Hornback ultimately gave it the final name. The game was
released in mid March 1992 on the DOS platform.
</item 46>

<item 47>
Chloe Sullivan
Chloe Sullivan is a fictional character in the television series "Smallville", which is based on the Superman and Superboy comics published by DC Comics.
Portrayed by series regular Allison Mack, the character was created exclusively for "Smallville" by series developers Alfred Gough and Miles Millar. Other than
main character Clark Kent, Chloe is the only main character to last the duration of the show, though Mack signed on for only five episodes in the tenth and
final season. The character has also appeared in various literature based on "Smallville", an internet series, and was then later adapted back into the original
Superman comics which inspired "Smallville".
</item 47>

<item 48>
Iron Man
After issue # 99 (March 1968), the Tales of Suspense series was renamed Captain America. An Iron Man story appeared in the one - shot comic Iron Man and
Sub-Mariner (April 1968), before the ``Golden Avenger ''made his solo debut with The Invincible Iron Man # 1 (May 1968). The series' indicia gives its copyright
title Iron Man, while the trademarked cover logo of most issues is The Invincible Iron Man. Artist George Tuska began a decade long association with the
character with Iron Man # 5 (Sept. 1968). Writer Mike Friedrich and artist Jim Starlin's brief collaboration on the Iron Man series introduced Mentor, Starfox,
and Thanos in issue # 55 (Feb. 1973). Friedrich scripted a metafictional story in which Iron Man visited the San Diego Comic Convention and met several Marvel
Comics writers and artists. He then wrote the multi-issue`` War of the Super-Villains'' storyline which ran through 1975.
</item 48>

<item 49>
Mandel Karlsson
Mandel Karlsson, also known as 91:an Karlsson or simply 91:an, is a Swedish comic book character and the main protagonist in the comic strip series "" (Eng: "№
91"). He was created in 1932 by Rudolf Petersson. The series is now published in its own bi-weekly comic book, "", and also as a single strip in the popular
weekly women's magazine "Året Runt".
</item 49>

<item 50>
Avengers: Age of Ultron
In the aftermath, the Hulk, unwilling to endanger Romanoff by being with her, departs in a Quinjet, while the Vision confronts and seemingly destroys Ultron's
last remaining body.
</item 50>

<item 51>
Marvel Comics
Marvel counts among its characters such well-known superheroes as Spider-Man, Iron Man, Captain America, Wolverine, Thor, Hulk, Ant-Man, such teams as the
Avengers, the Guardians of the Galaxy, the Fantastic Four, the Inhumans and the X-Men, and antagonists such as Doctor Doom, The Enchantress, Green Goblin,
Ultron, Doctor Octopus, Thanos, Magneto and Loki. Most of Marvel's fictional characters operate in a single reality known as the Marvel Universe, with locations
that mirror real-life cities. Characters such as Spider-Man, the Fantastic Four, the Avengers, Daredevil and Doctor Strange are based in New York City, whereas
the X-Men have historically been based in Salem Center, New York and Hulk's stories often have been set in the American Southwest.
</item 51>

<item 52>
Jean-François Miniac
Jean-François Miniac (born 1967), better known under his pen name Solidor, is a French comic book creator (writer and artist). He was born in Paris born,
February 17, 1967, and lives in France.
</item 52>

<item 53>
Parallel Worlds (book)
Parallel Worlds: A Journey Through Creation, Higher Dimensions, and the Future of the Cosmos is a popular science book by Michio Kaku first published in 2004.
</item 53>

<item 54>
Marvel Comics
Goodman increased the price and size of Marvel's November 1971 cover-dated comics from 15 cents for 36 pages total to 25 cents for 52 pages. DC followed suit,
but Marvel the following month dropped its comics to 20 cents for 36 pages, offering a lower-priced product with a higher distributor discount.
</item 54>

<item 55>
Empire (comics)
Empire is an American comic book limited series created by Mark Waid and Barry Kitson. It has been published by Gorilla Comics (an Image Comics imprint), DC
Comics, and a partnership between Thrillbent and IDW Publishing.
</item 55>

<item 56>
Gemini Division
Gemini Division is an American science fiction series of five- to seven-minute long episodes created by Electric Farm Entertainment which went into production
in March 2008. Based on an original story by Brent Friedman the online series was developed by Joshua Stern. The show currently airs on NBC.com as part of their
online content lineup. The series began August 18, 2008. The series stars Rosario Dawson, who worked with Electric Farm Entertainment on the Webby nominated
cult internet series "Afterworld". J Alex Reed and Duane Loose will be showrunners, while Brent Friedman and Stan Rowgow serve as executive producers. The
writing staff includes Brent Friedman, Andy Black, Lawrence Frank, and Jacqui Zambrano. Stan Rogow is also credited as Director and is presumed to direct a
number of the episodes with the rest being directed by Neal Israel. Web content development is being managed by producers Ben Raab and Deric Hugues web content
producers.
</item 56>

<item 57>
Marvel Comics
Walt Disney Parks and Resorts plans on creating original Marvel attractions at their theme parks, with Hong Kong Disneyland becoming the first Disney theme park
to feature a Marvel attraction. Due to the licensing agreement with Universal Studios, signed prior to Disney's purchase of Marvel, Walt Disney World and Tokyo
Disney are barred from having Marvel characters in their parks. However, this only includes characters Universal is currently using, other characters in their
"families" (X-Men, Avengers, Fantastic Four, etc.), and the villains associated with said characters. This clause has allowed Walt Disney World to have meet and
greets, merchandise, attractions and more with other Marvel characters not associated with the characters at Islands of Adventures, such as Star-Lord and Gamora
from Guardians of the Galaxy as well as Baymax and Hiro from Big Hero 6.
</item 57>

<item 58>
Howard the Duck (film)
Howard the Duck is a 1986 American comic science fiction film directed by Willard Huyck and starring Lea Thompson, Jeffrey Jones, and Tim Robbins. Based on the
Marvel comic book of the same title, the film was produced by Gloria Katz and written by Huyck and Katz, with George Lucas as executive producer. The screenplay
was originally intended to be an animated film, but the film adaptation became live-action because of a contractual obligation. Although several TV adaptations
of Marvel characters had aired during the preceding 21 years, this was the first theatrically released feature film, coming after the serial Captain America.
</item 58>

<item 59>
Iron Man
After issue # 99 (March 1968), the Tales of Suspense series was renamed Captain America. An Iron Man story appeared in the one - shot comic Iron Man and
Sub-Mariner (April 1968), before the ``Golden Avenger ''made his solo debut with Iron Man # 1 (May 1968). The series' indicia gives its copyright title Iron
Man, while the trademarked cover logo of most issues is The Invincible Iron Man. Artist George Tuska began a decade long association with the character with
Iron Man # 5 (Sept. 1968). Writer Mike Friedrich and artist Jim Starlin's brief collaboration on the Iron Man series introduced Mentor, Starfox, and Thanos in
issue # 55 (Feb. 1973). Friedrich scripted a metafictional story in which Iron Man visited the San Diego Comic Convention and met several Marvel Comics writers
and artists. He then wrote the multi-issue`` War of the Super-Villains'' storyline which ran through 1975.
</item 59>

<item 60>
Metal Mickey
The character of Metal Mickey first appeared on British television in the ITV children's magazine show "The Saturday Banana," produced by Southern Television in
1978. Humphrey Barclay saw Mickey on Jimmy Savile's 'Jim'll Fix It' television show. Seeing the children chatting in the marketplace with the friendly robot,
this led to the creation of the "Metal Mickey" television show. Within a month the pilot had been video-taped and shortly after this the series went live with
its first six episodes. 41 episodes were made in total, broadcast over three separate seasons between September 1980 and January 1983. The show attracted
viewing figures of around 12 million at its peak. Micky Dolenz, formerly of The Monkees pop group, was brought in to produce and direct the series along with
Nic Phillips and David Crossman.
</item 60>

<item 61>
Eye of Agamotto
The Eye of Agamotto appeared in Doctor Strange (2016). The Eye has the ability to manipulate probabilities and time, as it contains the Time Stone, which is one
of the Infinity Stones. The Eye reappears in Strange's possession during Thor: Ragnarok (2017) when Thor seeks the whereabouts of his father. The Eye once again
appears in Avengers: Infinity War (2018), in which it is targeted by Thanos, who is collecting the Infinity Stones. After arriving and fighting against Thanos
on Titan, Thanos manages to snatch and crush the eye, revealing it as a fake as the Time Stone is not present in it. Strange ultimately surrenders the Time
Stone to Thanos in exchange for sparing Tony Stark's life.
</item 61>

<item 62>
Cody Martin
Cody Martin (played by Cole Sprouse) is a main character created by Danny Kallis and Jim Geoghan for "The Suite Life of Zack & Cody" and its sequel/spin-off
"The Suite Life on Deck". Cody also appeared on cross-over episodes of other Disney Channel series, such as "That's So Raven", "Wizards of Waverly Place",
"Hannah Montana", "I'm in the Band", "So Random!" and the special, "".
</item 62>

<item 63>
20th Century Boy
Although the lyrical content of a lot of Marc Bolan's songs is ambiguous, analysis of the multi track recordings of 20th Century Boy reveals the first line of
the song to be ``Friends say it's fine, friends say it's good / Everybody says it's just like Robin Hood, ''and not the often misquoted``... just like rock 'n'
roll.''
</item 63>

<item 64>
Pedrito el Drito
One of the most enduring characters in the history of Italian comics, Pedrito el Drito was created by Terenghi in 1952, making his first appearances as a naive
cowboy in the appendix to comic books "Forza John!" and "Rocky Rider". Promoted sheriff, in 1953 his stories started being regularly published on the comic
magazines "Il Monello" and "Intrepido". In the 1990s the comic series was published in "Corriere dei Piccoli" and "Lupo Alberto". In spite of its western
setting, the series was built as a humorous family saga based on the typical characters of an aggressive wife and a henpecked husband.
</item 64>

<item 65>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil
War (2016). He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's
film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the
World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 65>

<item 66>
Lieutenant Boomer
Lieutenant Boomer, later known as Colonel Boomer, was a character on the 1978-1979 television series "Battlestar Galactica" and its spin-off series "Galactica
1980". He was portrayed on both series by Herbert Jefferson Jr. Boomer was a lieutenant in the Colonial Service, an officer with a background in engineering and
communications. He was also an ace Colonial Viper pilot, and had pulled a tour of duty in the frozen environment of Ice Station Thule; this made Boomer useful
for similar missions in the series, such as in the episode "Gun on Ice Planet Zero".
</item 66>

<item 67>
John Kassir
John Kassir (born October 24, 1957) is an American actor and voice actor. He is known as the voice of the Crypt Keeper in HBO's Tales from the Crypt franchise.
Kassir is also known for his role as Ralph in the Off - Broadway show Reefer Madness, as well as its film adaptation, as well as his voice over work as Buster
Bunny (taking over for Charlie Adler late in the final season of Tiny Toon Adventures), Ray ``Raymundo ''Rocket on Rocket Power, the mischievous raccoon Meeko
in Pocahontas and its direct - to - video sequel, Jibolba in the Tak and the Power of Juju video game series, Pete Puma in The Looney Tunes Show, and Deadpool
in X-Men Legends II: Rise of Apocalypse and the Marvel: Ultimate Alliance series. He has also done the voice of Rizzo for the Spyro game, Skylanders: Spyro's
Adventure, and voiced Ghost Roaster in Skylanders: Giants, as well as Short Cut in Skylanders: Trap Team and Pit Boss in Skylanders: Imaginators.
</item 67>

<item 68>
Weird Shadows Over Innsmouth
Weird Shadows Over Innsmouth is an anthology of Cthulhu Mythos stories edited by Stephen Jones. It was published by Fedogan & Bremer in 2005 in an edition of
2,100 copies of which 100 were signed. The anthology contains a discarded draft of the H. P. Lovecraft novella "The Shadow Over Innsmouth" and several stories
by other authors written as sequels to the Lovecraft story. Eight of the stories are original to this collection. Others first appeared in the magazines "The
Acolyte" and "The Spook" or in anthologies.
</item 68>

<item 69>
L.E.G.I.O.N.
L.E.G.I.O.N. is a science fiction comic book created by Keith Giffen, Bill Mantlo and Todd McFarlane and published by DC Comics. The principal subject of the
comic book is a team of fictional extraterrestrial superheroes. The characters first appeared in "Invasion!" #1 (December 1988). The original series chronicled
the formation and activity of an interplanetary police force whose mission was to act as a peace-keeping force in their galaxy.
</item 69>

<item 70>
Ultimate Adventures
Ultimate Adventures was a six-issue comic book, written by Ron Zimmerman and drawn by Duncan Fegredo, and published by Marvel Comics. It starred Hawk-Owl and
Woody, two characters who were purposefully designed as blatant parodies of Batman and Robin. At the time of its publication, it was the only Ultimate title to
introduce characters who were not explicitly based on pre-existing Marvel characters. ("Ultimate Spider-Man" followed suit with Geldoff and the series "Ultimate
X-Men" has since added the characters of Syndicate and Magician.)
</item 70>

<item 71>
Batman
The Dark Knight is the nickname of the superhero Batman who appears in American comic books published by DC Comics. Batman was first referred to by the nickname
in Batman # 1 (Spring 1940), in a story written by Bill Finger.
</item 71>

<item 72>
Cosmic Boy
BULLET::::- Cosmic Boy, along with Saturn Girl and Lightning Lad, made his live-action debut in the eleventh episode of the eighth season of the CW series
"Smallville", portrayed by actor Ryan Kennedy. In the episode, Rokk is seen as the silent leader type. The most determined of the group, Rokk comes the closest
to killing Chloe Sullivan, only to be stopped by Clark Kent, who informs Rokk that any Legion inspired by him should never resort to murder. When the group does
defeat Brainiac by extracting him from Chloe - Rokk playing a crucial role as he magnetically extracts the particles of Brainiac from her body - Rokk changes
the Legion rules accordingly. Just before he leaves, Rokk warns Clark of the days ahead, telling him to be careful. Though mainly referred to as Rokk, Lightning
Lad calls him "Cos" at one point in the episode. He later returns in the season finale to give Clark a new Legion ring after his was destroyed in "Infamous" and
warns him that nothing can stop Doomsday from killing him. He gives Clark the ring and tells him to send Doomsday to the future, as the Legion is prepared to
fight him there.
</item 72>

<item 73>
The Deathless Devil
The Deathless Devil () is a 1972 Turkish action film, co-written, produced and directed by Yılmaz Atadeniz, starring Kunt Tulgar as a young man who takes up his
father's mantle as masked crimefighter Copperhead to defeat the evil Dr. Satan. The film, which went on nationwide general release on , was released in the US
by Mondo Macabro in 2005 on a double-bill DVD with "Tarkan Versus the Vikings". The film is a remake of the 1940 serial "Mysterious Doctor Satan".
</item 73>

<item 74>
Trollkins
Trollkins is a 1981 animated series produced by Hanna-Barbera Productions that aired for one season on CBS. The show was inspired from "The Dukes of Hazzard"
and "The Smurfs". Essentially a cross between "The Smurfs" (which incidentally premiered the same day, September 12, 1981, in the same time slot at 8:30 ET) and
"The Dukes of Hazzard", it followed the (mis)adventures of Blitz, Pixlee, and Flooky.
</item 74>

<item 75>
Comet in Moominland
Comet in Moominland (Swedish: "Kometjakten" / "Mumintrollet på kometjakt" / "Kometen kommer") is the second in Finnish author Tove Jansson's series of Moomin
books. Published in 1946, it marks the first appearance of several main characters, such as Snufkin and the Snork Maiden.
</item 75>

<item 76>
Boyd Kirkland
Boyd Douglas Kirkland (November 4, 1950 – January 27, 2011) was an American television director of animated cartoons. He was best known for his work on "X-Men
Evolution". His other famous works included "". He suffered from idiopathic pulmonary fibrosis (IPF) and interstitial lung disease (ILD). While in ICU at Ronald
Reagan UCLA Medical Center, he died waiting for a lung transplant on January 27, 2011. He has a book dedicated to him called Guardians of the Galaxy cosmic
team-up.
</item 76>

<item 77>
Atomic Playboys
Atomic Playboys is the first studio album by guitarist Steve Stevens, released in 1989 through Warner Bros. Records; a remastered edition containing two bonus
tracks was reissued on August 5, 2013 through Rock Candy Records. The album reached No. 119 on the U.S. "Billboard" 200 chart. The cover art was done by
surrealist artist H.R. Giger, who designed the Xenomorph creature in the "Alien" film series.
</item 77>

<item 78>
Andy Serkis
In 2015, Serkis began playing Ulysses Klaue in the Marvel Cinematic Universe, beginning with Avengers: Age of Ultron, which will be followed by Black Panther
(2018). Serkis has his own production company and motion capture workshop, The Imaginarium Studios in London, which he used for Jungle Book. He made his
directorial debut with Imaginarium's 2017 film Breathe.
</item 78>

<item 79>
The Miracle Child
The Miracle Child (French: L'enfant du miracle) is a 1932 French science fiction film based on a play of the same name by Robert Charvay and Paul Gavault. The
plot of the film centers around a widow named Blanche Montel who endeavours to find a man with whom to produce a child so that she can pretend that the child
was her late husband's and so inherit a fortune. In a scene which has been cited as particularly humorous, a few characters interrupt a Spiritualist séance and
are subsequently believed to be ghosts. Ginette Leclerc's minor role in "The Miracle Child" was one of her first acting roles in a long and successful career.
</item 79>

<item 80>
Flash Thompson
Created by writer Stan Lee and artist Steve Ditko, Flash Thompson first appeared in "Amazing Fantasy" #15 (August 1962), the same issue Spider-Man first
appeared in. He was a regular character in "The Amazing Spider-Man" series for its first four years, leaving the cast in "The Amazing Spider-Man" #47 (April
1967) to serve in the Vietnam War. Though he reappeared in the comic a few times while on leave, he did not return to the regular cast until issue #105
(February 1972).
</item 80>

<item 81>
Separation of Light from Darkness
The Separation of Light from Darkness is, from the perspective of the Genesis chronology, the first of nine central panels that run along the center of
Michelangelo's Sistine Chapel ceiling and which depict scenes from the Book of Genesis. Michelangelo probably completed this panel in the summer of 1512, the
last year of the Sistine ceiling project. It is one of five smaller scenes that alternate with four larger scenes that run along the center of the Sistine
ceiling. The "Separation of Light from Darkness" is based on verses 3–5 from the first chapter of the Book of Genesis:
</item 81>

<item 82>
Evil Con Carne
Evil Con Carne is an American animated series/spin-off of "Grim & Evil" and sister show of "The Grim Adventures of Billy & Mandy", created by Maxwell Atoms. The
series first appeared on Cartoon Network during the show "Grim & Evil", along with "The Grim Adventures of Billy & Mandy". The two series later became separate
programs in 2003. While "The Grim Adventures of Billy & Mandy" ran for six seasons, "Evil Con Carne" only ran for fourteen episodes and ended on October 22,
2004. It was also part of Cartoon Network's brand, "Cartoon Cartoons", and is the 15th and final cartoon of the series (albeit when it was part of "Grim &
Evil", due to the "Cartoon Cartoons" brand being temporarily discontinued earlier in October 2003; the show itself is considered by some to be a "Cartoon
Cartoon" regardless). An official series finale, titled "Company Halt", aired on March 16, 2007.
</item 82>

<item 83>
The Four and Twenty Elders Casting their Crowns before the Divine Throne
The Four and Twenty Elders Casting their Crowns before the Divine Throne is a pencil drawing and watercolour on paper by the English poet, painter and
printmaker William Blake. Created circa 1803–1805, the drawing has been held in London's Tate gallery since 1949. It is likely a visionary and hallucinatory
summary of scenes from Chapters 4 and 5 of the Book of Revelation when the throne of God was presented to the prophet Saint John the Divine.
</item 83>

<item 84>
The Crossovers
The Crossovers is a comic book series created in 2003 by Robert Rodi (writer), Mauricet (penciller #1-6) and Ernie Colón (inker), and published by CrossGen. The
comics are self-referential and multi-genre satire.
</item 84>

<item 85>
Robin in other media
The Dick Grayson version of Robin made his first appearance during the first season of Batman: The Animated Series (1992 -- 1995), voiced by Loren Lester. He
only made occasional appearances due to Bruce Timm's insistence that Batman worked best as a solo hero as already proven in the first two Burton films. The
second season was known as The Adventures of Batman and Robin, as per orders of the Warner Bros. executives who wished for more frequent appearances of Robin to
be made throughout the season. The Robin costume is identical to Tim Drake's Robin costume from the comics.
</item 85>

<item 86>
Shadow Star
Shadow Star, known in Japan as , is a Japanese manga series created by Mohiro Kitoh, originally serialized in Kodansha's seinen magazine "Afternoon". The
Japanese name is an abbreviation of , which roughly translates to "Corpse of a Star; A Precious Child". In the United States, it was licensed by Dark Horse and
serialized in "Super Manga Blast!".
</item 86>

<item 87>
Bruce Davidson (photographer)
Bruce Landon Davidson (born September 5, 1933) is an American photographer. He has been a member of the Magnum Photos agency since 1958. His photographs,
notably those taken in Harlem, New York City, have been widely exhibited and published. He is known for photographing communities usually hostile to outsiders.
</item 87>

<item 88>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 88>

<item 89>
The Son of Bigfoot
The Son of Bigfoot is a Belgian and French computer - animated comedy film that was released on 11 August 2017 in several countries. It is directed by Ben
Stassen and Jeremy Degruson. Upon release, the film received positive reviews from critics and grossed $40 million worldwide against its $30 million budget.
</item 89>

<item 90>
Smallville
Smallville is an American television series developed by writer-producers Alfred Gough and Miles Millar, based on the DC Comics character Superman created by
Jerry Siegel and Joe Shuster. The series, initially broadcast by The WB, premiered on October 16, 2001. After "Smallville"s fifth season, The WB and UPN merged
to form The CW, the series' later United States broadcaster. "Smallville", which ended its tenth and final season on May 13, 2011, follows Clark Kent (Tom
Welling) in the fictional town of Smallville, Kansas, before he becomes known as Superman. The first four seasons focus on Clark and his friends in high school.
After season five "Smallville" ventures into adult settings, eventually focusing on his career at the "Daily Planet" and introducing other DC comic-book
superheroes and villains.
</item 90>

<item 91>
List of Charlie and the Chocolate Factory characters
Charlie Bucket is a title character and the protagonist of Charlie and the Chocolate Factory, its sequel Charlie and the Great Glass Elevator, and the film
adaptations of these books. He is depicted as a kind - hearted, nice, selfless, sweet, brave, but poor boy that lives with his mother, father and four bedridden
grandparents. Charlie was to have been a little black boy at the outset, but the detail was changed at the insistence of Dahl's literary agent to better appeal
to audiences. In 1971, he has a newspaper route after school. He and his family follow the progress of the hunt for the Golden Tickets in newspapers, in films,
and on television. Unlike the first four finalists, Charlie is honest and generous. In the 1971 film, Charlie was portrayed by Peter Ostrum, in his only film
appearance. His nationality is never explicitly stated, but in the 1971 film, he speaks with an American accent, and in the 2005 film, he speaks with an English
accent. The filmmakers have stated that it was their intention that Charlie's hometown be kept ambiguous.
</item 91>

<item 92>
Batman Beyond
Batman Beyond (known as Batman of the Future in Latin America, Europe, Asia and Australia) is an American animated television series developed by Bruce Timm,
Paul Dini, and Alan Burnett and produced by Warner Bros. Animation in collaboration with DC Comics as a continuation of the Batman legacy. Depicting a teenaged
Batman in a futuristic Gotham City under the tutelage of an elderly Bruce Wayne, the series began airing on January 10, 1999, and ended its run on December 18,
2002. After 52 episodes spanning three seasons and one direct-to-video , the series was put on hold for the "Justice League" animated series, despite the
network having announced plans for a fourth season.
</item 92>

<item 93>
Avengers: Age of Ultron
The Avengers fight amongst themselves when Stark secretly uploads J.A.R.V.I.S. -- who is still operational after hiding from Ultron inside the Internet -- into
the synthetic body. Thor returns to help activate the body, explaining that the gem on its brow -- one of the six Infinity Stones, the most powerful objects in
existence -- was part of his vision. This ``Vision ''and the Maximoffs accompany the Avengers to Sokovia, where Ultron has used the remaining vibranium to build
a machine to lift a large part of the capital city skyward, intending to crash it into the ground to cause global extinction. Banner rescues Romanoff, who
awakens the Hulk for the battle. The Avengers fight Ultron's army while Fury arrives in a Helicarrier with Maria Hill, James Rhodes and S.H.I.E.L.D. agents to
evacuate civilians. Pietro dies when he shields Barton from gunfire, and a vengeful Wanda abandons her post to destroy Ultron's primary body, which allows one
of his drones to activate the machine. The city plummets, but Stark and Thor overload the machine and shatter the landmass.
</item 93>

<item 94>
The Thundermans
The series revolves around the Thundermans, a family with superpowers who try to live normal lives in the fictional town of Hiddenville. Phoebe dreams of being
a superhero and using her powers for good, while her twin brother Max wants to be the next big supervillain and use his powers for evil. Parents Hank and Barb
attempt to live normal lives and not use their superpowers - albeit not very successfully - while Nora and Billy enjoy using theirs whenever possible. A former
supervillain named Dr. Colosso has been transmogrified into a rabbit and lives in Max's lair in the basement, offering him advice on becoming a villain.
</item 94>

<item 95>
Spider-Man (1967 TV series)
Spider - Man is an animated television series in the superhero fiction genre. It was the original animated TV series based on the Spider - Man comic book series
created by writer Stan Lee and designed by artist Steve Ditko, and was jointly produced in Canada (voice acting) and the United States (animation). The first
two seasons aired on the ABC television network, and the third was distributed in syndication. Grantray - Lawrence Animation produced the first season, and
seasons two and three were produced by Krantz Films in New York City. The show starred Paul Soles as Peter Parker (Spider - Man). The series ran from September
9, 1967, to June 14, 1970.
</item 95>

<item 96>
Who Wants to Be a Superhero?
Who Wants to Be a Superhero? was a super hero genre reality TV series broadcast on the Sci Fi Channel produced by Nash Entertainment and POW! Entertainment. The
show was created by Stan Lee and Nash Entertainment. a junior version of the show was broadcast on BBC Two/CBBC in the UK.
</item 96>

<item 97>
Robert Herman
Robert Herman (August 29, 1914 – February 13, 1997) was a United States scientist, best known for his work with Ralph Alpher in 1948-50, on estimating the
temperature of cosmic microwave background radiation from the Big Bang explosion.
</item 97>

<item 98>
Nightcrawler (comics)
After hinting for many years that Mystique was indeed Nightcrawler's biological mother, it was confirmed by writer Scott Lobdell in X-Men Unlimited # 4. In
2003, it was revealed that although Mystique was married to a wealthy German, Herr Wagner, Nightcrawler's father was Azazel, a member of a race of demonic -
looking mutants known as the Neyaphem which date back to Biblical times that were banished to another dimension by a race of angelic mutants. The storyline was
furthered by the revelation that fellow X-Man Archangel's healing blood did not heal Nightcrawler, and in fact caused him great pain.
</item 98>

<item 99>
Stevie Wonder
Wonder was put in the care of producer and songwriter Clarence Paul, and for a year they worked together on two albums. Tribute to Uncle Ray was recorded first,
when Wonder was still 11 years old. Mainly covers of Ray Charles's songs, it included a Wonder and Paul composition, ``Sunset ''. The Jazz Soul of Little Stevie
was recorded next, an instrumental album consisting mainly of Paul's compositions, two of which,`` Wondering'' and ``Session Number 112 '', were co-written with
Wonder. Feeling Wonder was now ready, a song,`` Mother Thank You'', was recorded for release as a single, but then pulled and replaced by the Berry Gordy song
``I Call It Pretty Music, But the Old People Call It the Blues ''as his début single; released summer 1962, it almost broke into the Billboard 100, spending one
week of August at 101 before dropping out of sight. Two follow - up singles,`` Little Water Boy'' and ``Contract on Love '', both had no success, and the two
albums, released in reverse order of recording -- The Jazz Soul of Little Stevie in September 1962 and Tribute to Uncle Ray in October 1962 -- also met with
little success.
</item 99>

<item 100>
Thanos
The character appears in various Marvel Cinematic Universe films, including The Avengers (2012), portrayed by Damion Poitier, and Guardians of the Galaxy
(2014), Avengers: Age of Ultron (2015), Avengers: Infinity War (2018), and its untitled sequel (2019), portrayed by Josh Brolin through voice and motion
capture. The character has appeared in various comic adaptations, including animated television series, arcade, and video games.
</item 100>
=== END ITEM id=091f3b0442a689b3 ===
