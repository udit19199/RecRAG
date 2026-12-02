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

This file has 5 items.

=== ITEM id=d3479181b61f2cad ===
Gold sentences and facts:
Sentence 0:  It was created by Jay Lender and Micah Wright, former writers for "The Angry Beavers", "SpongeBob SquarePants", and "Phineas and Ferb".
  Fact 0.0: The series was created by Jay Lender.
  Fact 0.1: The series was created by Micah Wright.
  Fact 0.2: Jay Lender was a former writer for The Angry Beavers.
  Fact 0.3: Jay Lender was a former writer for SpongeBob SquarePants.
  Fact 0.4: Jay Lender was a former writer for Phineas and Ferb.
  Fact 0.5: Micah Wright was a former writer for The Angry Beavers.
  Fact 0.6: Micah Wright was a former writer for SpongeBob SquarePants.
  Fact 0.7: Micah Wright was a former writer for Phineas and Ferb.
Sentence 1:  The series chronicles the adventures and endeavors of the title character and his various friends in the fictional underwater city of Bikini Bottom.
  Fact 1.0: The series chronicles the adventures and endeavors of the title character and his various friends.
  Fact 1.1: The series is set in the fictional underwater city of Bikini Bottom.

Retrieved items:
<item 1>
Rock Bottom (SpongeBob SquarePants)
"Rock Bottom" is the 34th episode of the first season of the American animated television series "SpongeBob SquarePants".

 It originally was produced in 1999 and aired on Nickelodeon in the United States on March 15, 2000.

 The series follows the adventures of the title character in the underwater city of Bikini Bottom.

 In the episode, SpongeBob becomes stranded in a abyssopelagic zone called Rock Bottom.
</item 1>

<item 2>
List of Beelzebub episodes
Beelzebub (べるぜバブ , Beruzebabu ) is a 2011 Japanese anime television series based on Ryūhei Tamura's manga series of the same name.

 The animated series was produced by Studio Pierrot+ under the direction of Yoshihiro Takamoto.

 The series follows high school delinquent Tatsumi Oga, who is forced to raise Beelzebub, the son of the Devil King who was sent to earth to destroy humanity.

 An original video animation was shown at the Jump Super Anime Tour between October 23 and November 21, 2010.

 The television series began airing in Japan on Yomiuri TV from January 9, 2011.

 The opening theme for the OVA is "Appare☆Boss Appears!

 Beelzebub" (アッパレ☆番長参上!べるぜバブ , Appare☆ Banchō Sanchō!

 Beruzebabu ) by Takeuchi Hiroaki.

 The television series uses six pieces of theme music, three openings and three endings.
</item 2>

<item 3>
SpongeBob SquarePants: Battle for Bikini Bottom
SpongeBob SquarePants: Battle for Bikini Bottom is a 2003 video game based on the animated series of the same name, developed by Heavy Iron Studios, AWE Games,
and Vicarious Visions, and published by THQ.

 The game was released for the PlayStation 2, Game Boy Advance (GBA), Xbox, and Nintendo GameCube consoles as well as a port for Microsoft Windows.

 The Microsoft Windows version of the game is a point-and-click adventure game, whereas the 6th generation platforms received a 3D platformer.

 The Game Boy Advance version received a 2D platformer.

 All versions of the game feature an original storyline, in which the player attempts to defend Bikini Bottom from an invasion of robots created by Plankton
with a machine called the Duplicatotron 3000, playing as SpongeBob in all versions, as well as Patrick and Sandy in the console versions.

 The game was released on October 31, 2003, in North America and in Europe on November 28, 2003.
</item 3>

<item 4>
SpongeBob SquarePants
SpongeBob SquarePants is an American animated television series created by marine biologist and animator Stephen Hillenburg for Nickelodeon.

 The series chronicles the adventures and endeavors of the title character and his various friends in the fictional underwater city of Bikini Bottom.

 The series' popularity has made it a media franchise, as well as the highest rated series to ever air on Nickelodeon, and the most distributed property of MTV
Networks.

 As of 2015, the media franchise has generated $12 billion in merchandising revenue for Nickelodeon.
</item 4>

<item 5>
Robocalypse
Robocalypse is a real-time strategy video game developed and published by Vogster Entertainment for the Nintendo DS handheld video game console.

 It has only been released in North America.

 It was created by Jay Lender and Micah Wright, former writers for "The Angry Beavers", "SpongeBob SquarePants", and "Phineas and Ferb".
</item 5>

<item 6>
Right Now Kapow
Right Now Kapow is an American animated sketch comedy television series produced by Warner Bros.

 Animation for Disney XD.

 It is the first collaboration between Warner Bros.

 Animation and Disney.

 The series premiered on September 19, 2016 and ended on May 31, 2017.

 The series was created by Justin Becker and Marly Halpern-Graser, who previously worked on the Cartoon Network series "Mad".

 Becker also worked on Adult Swim infomercials, and Halpern-Graser also worked on Cartoon Network's "DC Nation".

 The series follows Dog, Candy, Ice Cream, Diamond, Plant, and Moon going on new adventures everyday...and find themselves in mischief.

 Every episode of the series has 3 main parts in every 11-minute segment and other random shorts.

 The series has a style of humor similar to Cartoon Network's previous series, "Mad".
</item 6>

<item 7>
Rodger Bumpass
Rodger Bumpass (born November 20, 1951) is an American actor and voice actor.

 He is best known for his long-running role as Squidward Tentacles on the American animated television series "SpongeBob SquarePants".

 He voices many other characters on the show, including Dr. Forrest and various anchovies.

 He also voiced The Chief in the animated series "Where on Earth Is Carmen Sandiego?

", and Mr. Besser, the school principal in the animated series "The Kids from Room 402".

 Bumpass has many other credits in animated films, animated television series, and video games.
</item 7>

<item 8>
Harvey Beaks
Harvey Beaks is an American animated television series created by C.H. Greenblatt for Nickelodeon.

 The series premiered on March 28, 2015 following the 2015 Kids' Choice Awards.
</item 8>

<item 9>
SpongeBob SquarePants (season 4)
The fourth season of the American animated television series "SpongeBob SquarePants", created by former marine biologist and animator Stephen Hillenburg, aired
on Nickelodeon from May 6, 2005 to July 24, 2007, and contained 20 episodes, beginning with the episodes "Fear of a Krabby Patty" and "Shell of a Man".

 The series chronicles the exploits and adventures of the title character and his various friends in the fictional underwater city of Bikini Bottom.

 The season was executive produced by series creator Hillenburg, while writer Paul Tibbitt acted as the supervising/co-executive producer and showrunner.

 The show underwent a hiatus on television as Hillenburg halted the production in 2002 to work on the film adaptation of the series, "The SpongeBob SquarePants
Movie".

 Once the film was finalized and the previous season had completed broadcast on television, Hillenburg wanted to end the show, but the success of the series led
to more episodes, so Tibbitt took over Hillenburg's position as showrunner and began working on a fourth season for broadcast in 2005.
</item 9>

<item 10>
Adventure Time
Adventure Time is an American animated television series created by Pendleton Ward for Cartoon Network.

 It follows the adventures of a boy named Finn (voiced by Jeremy Shada) and his best friend and adoptive brother Jake (John DiMaggio)— a dog with the magical
power to change shape and size at will.

 Finn and Jake live in the post-apocalyptic Land of Ooo, where they interact with Princess Bubblegum (Hynden Walch), the Ice King (Tom Kenny), Marceline the
Vampire Queen (Olivia Olson), BMO (Niki Yang), and others.

 The series is based on a 2007 short produced for Nicktoons and Frederator Studios' animation incubator series "Random!

 Cartoons".

 After the short became a viral hit on the Internet, Cartoon Network commissioned a full-length series, which previewed on March 11, 2010, and officially
premiered on April 5, 2010.
</item 10>

<item 11>
SpongeBob, You're Fired
"SpongeBob, You're Fired" is a television special of the American animated television series "SpongeBob SquarePants".

 It serves as the 11th episode of the ninth season and the 189th overall episode.

 The animation directors were the supervising director, Alan Smart and Tom Yasumi, and was written by Marc Ceccarelli, Luke Brookshier, and Mr. Lawrence.

 Ceccarelli and Brookshier also served as storyboard directors.

 The episode originally aired in Greece on July 3, 2013.

 In the United States, it aired on Nickelodeon on November 11.

 In this episode of the series, which follows the adventures and endeavors of the title character and his various friends in the underwater city of Bikini
Bottom, SpongeBob gets fired from the Krusty Krab after Mr. Krabs discovers he can save a nickel by eliminating him.

 SpongeBob subsequently decides to apply at other restaurants.
</item 11>

<item 12>
List of SpongeBob SquarePants episodes
"SpongeBob SquarePants" is an American animated television series created by marine biologist and animator Stephen Hillenburg for Nickelodeon.

 The series is set in the fictional underwater city of Bikini Bottom, and centers on the adventures and endeavors of SpongeBob SquarePants, an over-optimistic
sea sponge that annoys other characters.

 Many of the ideas for the show originated in an unpublished, educational comic book titled "The Intertidal Zone", which Hillenburg created in the mid-1980s.

 He began developing "SpongeBob SquarePants" into a television series in 1996 after the cancellation of "Rocko's Modern Life", another Nickelodeon television
series which Hillenburg previously directed.
</item 12>

<item 13>
Bagboy (TV special)
Bagboy is a 2015 American television special produced for Adult Swim, and aired on February 21, 2015, to positive critical reception.

 Written and directed by Tim Heidecker and Eric Wareheim for Abso Lutely Productions and John C. Reilly, the special is a fictional sitcom pilot in the universe
of "Tim and Eric Awesome Show, Great Job!

", written by and starring Reilly's recurring "Tim and Eric" character Dr. Steve Brule.

 This is the second "Tim and Eric" spin-off to feature the Dr. Steve Brule character after "Check it Out!

 with Dr. Steve Brule".
</item 13>

<item 14>
Band Geeks
"Band Geeks" is the second part of the 15th episode of the second season, and the second half of the 35th episode overall, of the American animated television
program "SpongeBob SquarePants".

 It originally aired on Nickelodeon in the United States on September 7, 2001.

 It was written by C. H. Greenblatt, Aaron Springer, and Merriwether Williams, and the animation was directed by Frank Weiss.

 Springer served as storyboard director, and Greenblatt served as storyboard artist.

 The song "Sweet Victory" by David Glen Eisley was featured in the episode and was later released on the album "" in 2005.
</item 14>

<item 15>
List of Adventure Time episodes
The pilot first aired in 2007, and it was later re-aired on the incubator series "Random!

 Cartoons" on Nicktoons Network.

 The pilot eventually leaked onto the internet and became a cult hit on YouTube.

 After Nickelodeon declined to turn the short into a full-fledged show, Cartoon Network purchased the rights, and "Adventure Time" launched as a series on April
5, 2010.
</item 15>

<item 16>
List of Harvey Beaks episodes
"Harvey Beaks" is an American animated television series created by C. H. Greenblatt for Nickelodeon that first aired on March 28, 2015.
</item 16>

<item 17>
List of Invader Zim characters
"Invader Zim" is an American animated television series created by Jhonen Vasquez and originally aired on Nickelodeon.

 The recurring cast includes voice actors Richard Steven Horvitz, Rodger Bumpass, Kevin McDonald ("The Kids in the Hall") and John de Lancie ("").

 Vasquez voices parts in the show.

 The show was cancelled early in its run and some episodes were unfinished.

 The show ran for two seasons before its cancellation.
</item 17>

<item 18>
List of Lab Rats characters
"Lab Rats", also known as "Lab Rats: Bionic Island" for its fourth season, is an American television sitcom that premiered on February 27, 2012, on Disney XD.

 It focuses on the life of teenager Leo Dooley, whose mother, Tasha, marries billionaire genius Donald Davenport.

 He meets Adam, Bree, and Chase, three bionic superhumans, with whom he develops an immediate friendship.

 It should be noted that the names of the Lab Rats imply that they were originally known as subjects A, B, C and D. Adam was born first, then Bree, then Chase,
and finally Daniel.
</item 18>

<item 19>
SpongeBob SquarePants (season 3)
The third season of the American animated television series "SpongeBob SquarePants", created by Stephen Hillenburg, aired on Nickelodeon from October 5, 2001 to
October 11, 2004, and consists of 20 episodes.

 The series chronicles the exploits and adventures of the title character and his various friends in the fictional underwater city of Bikini Bottom.

 The season was executive produced by series creator Hillenburg, who also acted as the showrunner.

 Hillenburg halted production on the show to work on the 2004 film adaptation of the series, "The SpongeBob SquarePants Movie".

 After production on the film, Hillenburg resigned from the show as its showrunner, and appointed staff writer Paul Tibbitt to overtake the position.

 Season 3 was originally set to end the series after the release of the film, but the success prevented the series from ending, leading to a fourth season.
</item 19>

<item 20>
Legends of Bikini Bottom
Legends of Bikini Bottom is an anthology series of six episodes in the American animated television series "SpongeBob SquarePants", as part of its seventh
season.

 As the name suggests, the episodes have plots involving things like monsters, magic and mythical creatures.

 The first episode called "Trenchbillies" first premiered on the online social networking service Facebook on January 27, 2011 before airing on Nickelodeon on
January 29, 2011.

 The four other episodes titled "Sponge-Cano!"

, "The Main Drain", "The Monster Who Came to Bikini Bottom" and "Welcome to the Bikini Bottom Triangle" premiered on Nickelodeon as part of an hour-long special
on January 28, 2011.

 The decision to air the series online was aimed at attracting "the young and the restless hooked to the internet and the social media."
</item 20>
=== END ITEM id=d3479181b61f2cad ===

=== ITEM id=b47025e430d54330 ===
Gold sentences and facts:
Sentence 0: Jeffrey Charles "Jeff" Ragsdale ( ) is an American author, documentary filmmaker, actor and stand-up comedian.
  Fact 0.0: Jeffrey Charles "Jeff" Ragsdale is an American author.
  Fact 0.1: Jeffrey Charles "Jeff" Ragsdale is a documentary filmmaker.
  Fact 0.2: Jeffrey Charles "Jeff" Ragsdale is an actor.
  Fact 0.3: Jeffrey Charles "Jeff" Ragsdale is a stand-up comedian.
Sentence 1: Millard Webb (6 December 1893 – 21 April 1935), was an American screenwriter and director.
  Fact 1.0: Millard Webb was born on 6 December 1893.
  Fact 1.1: Millard Webb died on 21 April 1935.
  Fact 1.2: Millard Webb was an American screenwriter.
  Fact 1.3: Millard Webb was an American director.

Retrieved items:
<item 1>
Howard R. Garis
Howard Roger Garis ((1873--) 25, 1873 – (1962--) 6, 1962 ) was an American author, best known for a series of books, published under his own name, that featured
the character of Uncle Wiggily Longears, an engaging elderly rabbit.

 Garis and his wife were possibly the most prolific children's authors of the early 20th century.

 Many of his books were illustrated by Lansing Campbell.
</item 1>

<item 2>
Joe McGinniss
Joseph R. McGinniss, Sr. (December 9, 1942 – March 10, 2014), known as Joe McGinniss, was an American non-fiction writer and novelist.

 The author of twelve books, he first came to prominence with the best-selling "The Selling of the President 1968" which described the marketing of
then-presidential candidate Richard Nixon.

 He is popularly known for his trilogy of bestselling true crime books — "Fatal Vision", "Blind Faith" and "Cruel Doubt" — which were adapted into TV miniseries
in the 1980s and 90s.

 His last book was "The Rogue: Searching for the Real Sarah Palin", an account of Sarah Palin, the former governor of Alaska who was the 2008 Republican
vice-presidential nominee.
</item 2>

<item 3>
Nathanael West
Nathanael West (born Nathan Weinstein; October 17, 1903 – December 22, 1940) was an American author, screenwriter and satirist.
</item 3>

<item 4>
Speedy West
Wesley Webb West (January 25, 1924 – November 15, 2003), better known as Speedy West, was an American pedal steel guitarist and record producer.

 He frequently played with Jimmy Bryant, both in their own duo and as part of the regular Capitol Records backing band for Tennessee Ernie Ford and many others.

 He also played on Loretta Lynn's first single.
</item 4>

<item 5>
Millard Webb
Millard Webb (6 December 1893 – 21 April 1935), was an American screenwriter and director.

 He directed 20 films between 1920 and 1933.

 His best-known film is the 1926 silent John Barrymore adventure "The Sea Beast" costarring Dolores Costello.

 Webb also directed the early sound Florenz Ziegfeld produced talkie "Glorifying the American Girl" released by Paramount in 1929.

 His active years were from 1916 to 1933.
</item 5>

<item 6>
Richard Yoo
Richard Yoo is an American entrepreneur, the co-founder and former CEO of the web hosting company Rackspace, and the founder and former CEO of web hosting
company ServerBeach.
</item 6>

<item 7>
Norman Gilliland
Norman Gilliland has been a producer on Wisconsin Public Radio since 1984, where he hosts classical music broadcasts, produces the interview program "University
of the Air," and reads for "Chapter A Day."

 He holds degrees in English and Broadcasting from the University of Florida and attended graduate school in English at Duke University, where he developed an
interest in broadcasting.

 He is also an active author with four published books, the historical novel "Sand Mansions" and its stand-alone sequel "Midnight Catch," "Downeast Ledge"
(2013), plus two nonfiction books about classical music--"Grace Notes for a Year" and "Scores to Settle."

 He has produced an audio drama based upon Dick Ringler's modern English translation of the Old English narrative Beowulf titled "Beowulf: The Complete Story—A
Drama" (ISBN  ).

 He was one of a handful of experts interviewed in the Academy Award winning short documentary .
</item 7>

<item 8>
Everett Greenbaum
Everett Greenbaum (December 20, 1919 – July 11, 1999) was an American television and film writer and actor who contributed to such shows as "The Andy Griffith
Show" (24 Episodes), "M*A*S*H" (35 Episodes), "Love American Style", "The Real McCoys" (32 Episodes), "Sanford and Son", and "The George Gobel Show".

 Greenbaum was a co-creator with Jim Fritzell of "Mister Peepers" an important early television show which starred Wally Cox.

 He wrote the Hollywood feature film "Good Neighbor Sam", as well as a series of films starring Don Knotts that included "The Shakiest Gun in the West", "The
Reluctant Astronaut", and "The Ghost and Mr. Chicken".
</item 8>

<item 9>
Uncle Wiggily
Uncle Wiggily Longears is the main character of a series of children's stories by American author Howard R. Garis.

 He began writing the stories for the "Newark News" in 1910.

 Garis penned an Uncle Wiggily story every day (except Sundays) for more than 30 years, and published 79 books within the author's lifetime.

 According to his obituary in the "Chicago Tribune", a walk in the woods in Verona, New Jersey was his inspiration.

 The books featured work by several illustrators, notably Lansing Campbell.

 Other illustrators of the series included George L. Carlson, Louis Wisa, Elmer Rache, Edward Bloomfield, Lang Campbell and Mary and Wallace Stover.
</item 9>

<item 10>
Bernard Malamud
Bernard Malamud (April 26, 1914 – March 18, 1986) was an American novelist and short story writer.

 Along with Saul Bellow and Philip Roth, he was one of the best known American Jewish authors of the 20th century.

 His baseball novel, "The Natural", was adapted into a 1984 film starring Robert Redford.

 His 1966 novel "The Fixer" (also filmed), about antisemitism in Tsarist Russia, won both the National Book Award and the Pulitzer Prize.
</item 10>

<item 11>
Roger Garis
Roger (Carroll) Garis, ((1901--) 10, 1901 – (1967--) 30, 1967 ) was an American author known as a writer for magazines and the author of "The Outboard Boys"
series of books.

 Roger also wrote several books under pseudonyms for the Stratemeyer Syndicate, as his parents did (see My Father Was Uncle Wiggily for further details).
</item 11>

<item 12>
Lionel Snell
Ramsey Dukes is the current and most well-known pen name of Lionel Snell, a contemporary English magician, publisher and author on magic and philosophy.

 He has also under the pen names Lemuel Johnston.

 Angerford and Lea, Adamai Philotunus and Per Anum Ad Astra.

 His regular satirical column "The Satanist's Diary" was published in the magazine "Aquarian Arrow" during the 1980s and early 1990s under the pen name The Hon
Hugo C StJ l'Estrange and included a multitude of other pen names as contributors.
</item 12>

<item 13>
Sandy Rothman
Sandy Rothman (born January 30, 1946, Miami, Florida) is a San Francisco Bay Area bluegrass multi-instrumentalist and record producer.

 He plays mandolin, dobro and banjo, and he also sings.

 Rothman was a friend and colleague of Grateful Dead bandleader Jerry Garcia, and a member of the Jerry Garcia Acoustic Band.

 He played bluegrass with Garcia and David Nelson as the Black Mountain Boys in 1964, and has played with Bill Monroe and his Blue Grass Boys, Earl Taylor, Red
Allen, Jimmie Skinner, Larry Sparks, the Kentucky Colonels, Country Joe McDonald, Kathy Kallick and Clarence White, among other musicians.

 He has been described as "one of the chief biscuits when and where bluegrass music is discussed, scribed, or performed in northern California."
</item 13>

<item 14>
Jeff Ragsdale
Jeffrey Charles "Jeff" Ragsdale ( ) is an American author, documentary filmmaker, actor and stand-up comedian.

 In 2011 he posted a flyer in New York City as a "social experiment", stating his phone number and asking people to call him, describing himself as "Jeff, one
lonely guy".

 He was overwhelmed with thousands of calls after photos of the flyer were posted on the internet.

 The experience led to his 2012 book "Jeff, One Lonely Guy", and indirectly to a 2013 pilot episode for a reality television show, "Being Noticed", and a
starring role in the 2014 documentary "Hotline".
</item 14>

<item 15>
Motor Boys
The Motor Boys were the heroes of a popular series of adventure books for boys at the turn of the 20th century issued by the Stratemeyer Syndicate under the
pseudonym of Clarence Young.

 This series was published by Cupples & Leon and was issued with dustjackets and glossy frontispiece.

 Howard Garis (author of the Uncle Wiggily stories) wrote many, if not all, of these stories.
</item 15>

<item 16>
Two Rivers Press
Two Rivers Press is an independent publishing house, based in the English town of Reading.

 Two Rivers Press was founded in 1994 by Peter Hay (1951–2003), a local artist.

 Its name reflects his enthusiasm for the town and its two rivers, the Kennet and the Thames, and its intention to explore "the place where art and history
meet".

 The name also gives a clue to the origins of the company in the, ultimately successful, opposition to Reading's proposed "Cross-Town Route", a road scheme that
would have seriously impacted the point at which the two rivers meet.
</item 16>

<item 17>
Jerry Beck
Jerry Beck (born February 9, 1955 in New York City) is an American animation historian, author, blogger, and video producer.

 The author and/or editor of several books on classic American animation and classic characters, including "The 50 Greatest Cartoons" (1994), "The Animated
Movie Guide" (2005), "Not Just Cartoons: Nicktoons!"

 (2007), "The Flintstones: The Official Guide to the Cartoon Classic" (2011), "The Hanna-Barbera Treasury: Rare Art Mementos from Your Favorite Cartoon
Classics" (2007), "The SpongeBob SquarePants Experience: A Deep Dive into the World of Bikini Bottom" (2013), "Pink Panther: The Ultimate Guide" (2005), and
"Looney Tunes and Merrie Melodies: A Complete Illustrated Guide to the Warner Bros.

 Cartoons" (with Will Friedwald, 1989) alongside "The 100 Greatest Looney Tunes Cartoons" (2010).

 He is also an authority on the making of modern films, with his books detailing the art of "Mr.
</item 17>

<item 18>
Jeff, One Lonely Guy
Jeff, One Lonely Guy is a 2012 nonfiction book by Jeff Ragsdale.

 It was published on March 20, 2012 by New Harvest.

 Dave Eggers selected the book for inclusion in The Best American Nonrequired Reading 2012, and it was a GQ 2012 "Book of the Year".

 In 2014 Amitava Kumar included portions of "Jeff, One Lonely Guy" in his newly released book, "A Matter of Rats: A Short Biography of Patna".

 Kumar previously interviewed Ragsdale and wrote about him in "The New York Times".
</item 18>

<item 19>
Nelson DeMille
Nelson Richard DeMille (born August 23, 1943) is an American author of action adventure and suspense novels.

 His novels include "Plum Island", "The Charm School", and "The Gold Coast".

 DeMille has also written under the pen names Jack Cannon, Kurt Ladner, Ellen Kay and Brad Matthews.
</item 19>

<item 20>
Collins &amp; Harlan
Collins & Harlan, the team of Arthur Collins and Byron G. Harlan formed a popular comic duet between 1903 and 1926.

 They sang ragtime standards as well as what were known as "Coon songs" – music sung by white performers in a black dialect.

 Their material also employed many other stereotypes of the time including Irishmen and farmers.

 Fellow recording artist Billy Murray nicknamed them "The Half-Ton Duo" as both men were rather overweight.

 Collins and Harlan produced many number one hits with recordings of minstrel songs such as "My Gal Irene", "I Know Dat I'll be Happy Til I Die", "Who Do You
Love?"

 and "Down Among the Sugarcane".

 Their song "That Funny Jas Band from Dixieland", recorded November 8, 1916, is among the first recorded uses of the word "jas" which eventually evolved to
"jass", and to the current spelling "jazz".
</item 20>
=== END ITEM id=b47025e430d54330 ===

=== ITEM id=9468f7b586bb5f0b ===
Gold sentences and facts:
Sentence 0: The military convention between Bulgaria and the Central Powers laid down the general plan for its campaign against the Kingdom of Serbia . It severely limited the control of the Bulgarian High Command over the Bulgarian 1st Army , which was designated part of a combined German , Bulgarian and Austro - Hungarian force commanded by Field Marshal August von Mackensen . He had recently led the German and Austro - Hungarian armies in the highly successful and victorious Gorlice -- Tarnów Offensive of the Central Powers against the Russian army on the Eastern Front . His army group was created specifically to wage war against the Serbian army in the pre-1913 borders of the country ( `` Old Serbia '' ) , to defeat it wherever it found it and to open the land route between Hungary and Bulgaria . As commander , Mackensen acted independently and received his directives only from the German High Command . However , the field marshal 's orders to his Bulgarian forces had to be relayed to the commander of the 1st Army by the Bulgarian General Staff , which left room for the latter to intervene when needed . According to the convention , the Bulgarian commander - in - chief retained full and direct control over the Bulgarian 2nd Army and its operations in Vardar Macedonia .
  Fact 0.0: The military convention between Bulgaria and the Central Powers laid down the general plan for Bulgaria's campaign against the Kingdom of Serbia.
  Fact 0.1: The military convention severely limited the control of the Bulgarian High Command over the Bulgarian 1st Army.
  Fact 0.2: The Bulgarian 1st Army was designated part of a combined German, Bulgarian and Austro-Hungarian force.
  Fact 0.3: The combined force was commanded by Field Marshal August von Mackensen.
  Fact 0.4: Mackensen had recently led the German and Austro-Hungarian armies in the highly successful and victorious Gorlice-Tarnów Offensive of the Central Powers against the Russian army on the Eastern Front.
  Fact 0.5: Mackensen's army group was created specifically to wage war against the Serbian army in the pre-1913 borders of the country ('Old Serbia').
  Fact 0.6: Mackensen's army group was created to defeat the Serbian army wherever it found it.
  Fact 0.7: Mackensen's army group was created to open the land route between Hungary and Bulgaria.
  Fact 0.8: As commander, Mackensen acted independently.
  Fact 0.9: Mackensen received his directives only from the German High Command.
  Fact 0.10: The field marshal's orders to his Bulgarian forces had to be relayed to the commander of the 1st Army by the Bulgarian General Staff.
  Fact 0.11: The relay of orders through the Bulgarian General Staff left room for the Bulgarian General Staff to intervene when needed.
  Fact 0.12: According to the convention, the Bulgarian commander-in-chief retained full and direct control over the Bulgarian 2nd Army.
  Fact 0.13: According to the convention, the Bulgarian commander-in-chief retained full and direct control over the 2nd Army's operations in Vardar Macedonia.

Retrieved items:
<item 1>
Bulgaria during World War I
The end of neutrality ( edit ) As 1914 came to an end , Bulgaria remained on the sidelines of World War I. Popular opinion lacked enthusiasm for entering the
conflict and supported the country 's stance of neutrality . At this point , Prime Minister Radoslavov adopted a `` wait and see '' policy while at the same
time he successfully probed the abilities of the warring alliances to satisfy Bulgarian territorial ambitions . A final commitment could be made only when one
of the sides had gained a decisive military advantage and had firmly guaranteed the fulfillment of Bulgarian national ideals . On the battlefields far from
Bulgaria , the war had entered a long period of stalemate with no side appearing to gain the upper hand . On the Western Front in February 1915 , the French
failed to break the German lines at the First Battle of Champagne , while further attempts at the Second Battle of Artois during May also came to an
unsuccessful conclusion . The Germans had decided to focus their efforts on the Eastern Front , where they had considerable success against the Russians in the
Second Battle of the Masurian Lakes in February 1915 , but their gains were largely negated at the Siege of Przemyśl in March .
</item 1>

<item 2>
Bulgaria during World War I
The build - up of Serbian forces along the Bulgarian border peaked by the first week of October 1915 , when 145 battalions , 25 squadrons and 316 guns were
concentrated and prepared for operations against Bulgaria . These forces represented half the entire Serbian Army of 288 battalions , 40 squadrons and 678 guns
. The plan relied heavily on the support of the Allies , from whom the Serbians expected to draw another 150,000 men for the defense of Vardar Macedonia . The
Serbian government pressed this issue before the governments of the major Entente powers , but was not able to negotiate any commitment on their part . France ,
Britain and Russia were unable and unwilling to dispatch large numbers of troops , and instead felt that Greece , which had a defensive treaty with Serbia ,
should act in case of a Bulgarian attack . Allied inactivity allowed the Central Powers to continue their preparations for the offensive undisturbed . By early
October , however , the Austro - Hungarians were unable to furnish the required minimum of 6 divisions for the attack , so the Germans had to step in with
additional forces .
</item 2>

<item 3>
Bulgaria’s strategic position and military strength made it desirable to both sides in World War I, while its claims against four Balkan neighbors shaped its
choice. In September 1915, it joined the Central Powers, whose promises better met its territorial demands. Though the alliance’s smallest member, Bulgaria
helped defeat Serbia, frustrate Romania’s aims, and sustain the Ottoman war effort by linking Germany with Istanbul. After rapid campaigns in 1915–16 secured
many Bulgarian goals, trench warfare on both
</item 3>

<item 4>
Germany and Austria-Hungary promised Bulgaria a 200-million-franc war loan, plus possible additional financing. A military convention at Pless coordinated the
conquest of Serbia: Germany and Austria-Hungary would act within 30 days, Bulgaria within 35; their forces—at least six and four divisions respectively—would
serve under Mackensen to defeat Serbia and secure a land link to Bulgaria. Bulgaria would mobilize within 15 days, provide another division to occupy Vardar
Macedonia, and receive German
</item 4>

<item 5>
Bulgaria during World War I
In addition , Germany and Austria - Hungary guaranteed the Bulgarian government a war loan of 200,000,000 francs and in case the war lasted longer than four
months , they guaranteed an additional supplementary loan . The third documented was concluded at the German Eastern military headquarters in Pless by the Chief
of the German General Staff Erich von Falkenhayn , the Chief of the Austro - Hungarian General Staff Count Franz Conrad von Hötzendorf and the delegate of the
Bulgarian government , Colonel Peter Ganchev . It was a military convention detailing the plan for the final defeat and conquest of Serbia . Germany and Austria
- Hungary were obliged to act against Serbia within thirty days of the signing of the convention , while Bulgaria had to do the same within 35 days of that date
. Germany and Austria - Hungary were to field at least six infantry divisions for the attack , and Bulgaria at least four infantry divisions according to their
established tables and organization . All these forces were to be placed under the command of Generalfeldmarschall August von Mackensen , whose task was `` to
fight the Serbian Army wherever he finds it and to open and insure as soon as possible a land connection between Hungary and Bulgaria '' .
</item 5>

<item 6>
Russia and France initially underestimated the Bulgarian-German negotiations, realizing in April that Entente pressure was pushing Bulgaria toward the Central
Powers. Russia’s ambassador urged opposition to Prime Minister Radoslavov and offered Tsar Ferdinand a French loan if Radoslavov were removed; Banque Perier
also proposed financing. These late efforts failed. In July 1914, German banks led by Disconto-Gesellschaft provided Bulgaria a 500-million-golden-leva loan, in
two installments
</item 6>

<item 7>
After Austria-Hungary’s defeat at Cer, German and Austro-Hungarian efforts failed to move Bulgaria from its firm position. Russia sought a Balkan alliance with
Serbia, Montenegro, and Bulgaria, proposing Serbian territorial concessions for Bulgarian neutrality or cooperation. Serbia resisted, prioritizing control of
the Vardar and its strategic position over territorial concessions. Russia nevertheless offered Bulgaria vague gains; France, which preferred Romania, also
considered offering Bulgaria Eastern Thrace up to the Midia–Enos line
</item 7>

<item 8>
In 1915, Allied leaders disagreed over how much territory to promise Bulgaria: Britain’s Grey urged restraint, while Lloyd George, Churchill, France, and Russia
favored concessions largely at Greece’s expense. Russia wanted a quick decision, but the Allies missed their best chance in spring. During summer, both sides
courted Bulgaria; the Allies funded opposition groups, while the Central Powers promised Bulgarian Balkan hegemony after Serbia’s defeat. Central Powers’
successes—including the Gallipoli stalemate and Russian retreat
</item 8>

<item 9>
Bulgaria during World War I
In November , while the decisive Serbian defeat unfolded , the French attempted to exert pressure on the Bulgarian 2nd Army , but were soon forced to halt their
attempts to drive north . The forces of General Maurice Sarrail that consisted of three French and one British division dug in along an 80 - kilometer front
from the river Cherna to Lake Doiran . With the fall of Pristina , Generail Sarrail realized that the Allies could no longer help the Serbians and decided to
begin pulling back his forces to Salonika . The Bulgarian High Command shifted its focus to the Allies in Macedonia and decided that the time was right to go on
the offensive . Several days were lost , however , in scouting , and it was only on 3 December that the 2nd army commenced a general advance . Nonetheless , the
French were able to retreat in good order towards Salonika . They were soon followed by the British , who were defeated at the Battle of Kosturino . On 11
December , the Bulgarian divisions reached the Greek border , where they were ordered to halt and warned repeatedly not to cross .
</item 9>

<item 10>
League of Nations
Civil War ( 1922 -- 23 ) Aspects Opposition Pacifism Anti-war movement Deployment Schlieffen Plan ( German ) Plan XVII ( French ) Warfare Military engagements
Naval warfare Convoy system Air warfare Cryptography Room 40 Horse use Poison gas Railways Strategic bombing Technology Trench warfare Total war Christmas truce
Last surviving veterans Civilian impact Atrocities Prisoners Casualties Economic history 1918 flu pandemic Destruction of Kalisz Rape of Belgium German
occupation of Belgium German occupation of Luxembourg German occupation of northeastern France Ober Ost Ottoman people Armenian Genocide Assyrian genocide
Pontic Greek genocide Urkun ( Kyrgyzstan ) Blockade of Germany Women Australia Popular culture German prisoners of war in the United States Agreements Partition
of the Ottoman Empire Sykes -- Picot Agreement Agreement of Saint - Jean - de-Maurienne French - Armenian Agreement Damascus Protocol Paris Peace Conference
Venizelos -- Tittoni agreement Treaties Treaty of Brest - Litovsk Treaty of Lausanne Treaty of London Treaty of Neuilly Treaty of St.
</item 10>

<item 11>
Bulgaria during World War I
The summer months of 1915 saw a decisive clash between the diplomacy of the Entente and the Central Powers . Marcel Dunan , a young French historian , reporter
for the French press and witness of the critical events , summarized the importance of this period for the entire course of the war by simply naming it the ``
Bulgarian Summer '' of 1915 . Bulgaria 's strategic geographic position and strong army now more than ever could provide a decisive advantage to the side that
managed to win its support . For the Allies , Bulgaria could provide needed support to Serbia , shore up Russia 's defenses , and effectively neutralize the
Ottoman Empire , while it could ensure the defeat of Serbia for the Central Powers , cut off Russia from its allies and open the way to Constantinople , thus
securing the continuous Ottoman war effort . Both sides had promised more or less the fulfillment of Bulgaria 's national aspirations , and the only problem
facing the Bulgarian prime minister was how to secure maximum gains in exchange for minimum commitments . During this time , many Entente and Central Powers
dignitaries were sent to Sofia in an effort to secure Bulgaria 's friendship and support .
</item 11>

<item 12>
Bulgaria during World War I
Allied representatives met with the leaders of the Bulgarian opposition parties and also provided generous financial support for opposition newspapers ; they
even attempted to bribe high - ranking government officials . Germany and Austria - Hungary were not willing to remain on the sidelines and dispatched to
Bulgaria Duke John Albert of Mecklenburg , the former ambassador to the Ottoman Empire Hans Freiherr von Wangenheim and Prince Hohenlohe , who openly declared
that after the defeat of Serbia , Bulgaria would assume hegemony of the Balkans . What seized Bulgarian interest the most was indeed the balance of military
power . The situation on the major European fronts was at that time developing markedly in favor of the Central Powers , and while the Allied operation in
Gallipoli turned into a costly stalemate , the Russians were being driven out of Galicia and Poland . Under these circumstances . the Central Powers were hoping
to secure Bulgaria at last . Still , it took Entente diplomacy more than a month to give an answer to Radoslavov 's questions and the reply proved far from
satisfactory . In reality , it hardly differed from the offer the Allies presented in May .
</item 12>

<item 13>
Bulgaria during World War I
Strategic geographic location and a strong military establishment made the country a desired ally for both warring coalitions , but Bulgaria 's regional
aspirations were difficult to satisfy because they included territorial claims against four Balkan countries . As the war progressed , the Central Powers of
Austria - Hungary and the German Empire found themselves in a better position to fulfil Bulgarian demands and persuaded the country to join their cause in
September 1915 . Though the smallest member of the Central Powers in area and in population , Bulgaria made vital contributions to their common war effort . Its
entry to the war heralded the defeat of Serbia , thwarted the foreign - policy goals of Romania , and ensured the continuation of the Ottoman war effort by
providing a geographical conduit for material assistance from Germany to Istanbul . Though the Balkan theatre of the war saw successful campaigns of rapid
movement in 1915 and 1916 , the conflict degraded into a state of attritional trench warfare on both the Northern and the Southern Bulgarian Fronts after most
Bulgarian territorial aspirations had been satisfied . This period of the war substantially weakened the Bulgarian economy , created various supply problems and
reduced the health and morale of Bulgarian troops on the front lines .
</item 13>

<item 14>
Bulgaria during World War I
As a result of this delay , the Serbians concentrated greater forces against the Bulgarian 2nd Army , which was the main obstacle sitting between them and the
Allies , but also the greatest threat to their retreat routes leading to Albania . Thus , when the operation started , the Serbians were not only able to resist
the 2nd Army , but also launch a desperate attempt to break through it at Kacanik and reach the Allies . They succeeded in doing so because of the slow advance
of the Austro - German and Bulgarian forces from the north and east due to the bad weather , bad roads and overextended supply lines . Mackensen had even pulled
back most of the 11th Army , leaving only two divisions in the first line , which greatly reduced the already weak will of the German forces to advance rapidly
. Despite this , the exhausted Serbians were not able to break through the northern group of the 2nd Army and retreated .
</item 14>

<item 15>
The Allies’ renewed offer failed to guarantee Serbian land concessions and omitted Southern Dobrudja, strengthening Bulgaria’s view that the Entente could not
control its Balkan allies. Bulgaria moved toward the Central Powers: Colonel Petar Ganchev went to Germany to negotiate a military convention, pro-German Nikola
Zhekov replaced War Minister Ivan Fichev, and Radoslavov sought Ottoman concessions. The Ottomans would negotiate only after Bulgaria aligned with the Central
Powers. Entente efforts to keep
</item 15>

<item 16>
After Italy joined the Entente in May 1915, Bulgaria’s strategic position and strong army made it a crucial prize for both sides. Entente diplomacy, led by
Britain, sought to win Bulgaria by offering Vardar Macedonia, with Russian support, while Central Powers also courted Sofia. Bulgaria could strengthen Serbia
and Russia and threaten the Ottomans for the Entente—or defeat Serbia, isolate Russia, and open the route to Constantinople for the Central Powers. Prime
Minister Radoslavov
</item 16>

<item 17>
In the First Balkan War, Bulgaria helped drive the Ottomans back toward Constantinople, defeated their 1913 counteroffensive, and captured Adrianople. Romania
then demanded territory for its wartime neutrality. In World War I, Bulgaria joined the Central Powers and helped occupy Serbia by December 1915, achieving its
goal of conquering Vardar Macedonia. Its army committed about 424,375 men and suffered roughly 37,000 casualties. Serbia’s defeat strengthened the Central
Powers, securing
</item 17>

<item 18>
Bulgaria during World War I
By the middle of December , the entire Kingdom of Serbia was occupied by the armies of the Central Powers and the Allies were pushed back to Salonika by the
Bulgarians . Within two months of its entry into the war Bulgaria , achieved its main war goal : the conquest of Vardar Macedonia . For the duration of military
operations against Serbia and the Entente in 1915 , the Bulgarian Army committed a total of around 424,375 men , while its casualties were held to around 37,000
men . By the end of 1915 , the Central Powers had established firm and unbroken control over a vast territory that stretched from the North Sea to Mesopotamia .
They also drew great political and military dividends from the defeat and occupation of Serbia . Bulgaria conquered almost all the territory it desired ,
Germany gained unrestricted access to the natural resources of Ottoman Asia , the Ottomans received much needed German matériel assistance and Austria - Hungary
secured its southern flank and could completely focus its attention on the Russian and Italian fronts .
</item 18>

<item 19>
Bulgaria during World War I
The Germans and Austrians then undertook new counterattacks to restore their positions . Finally , in May 1915 , Italy entered the war on the side of the
Entente . Under these circumstances , the military and political value of the neutral Balkan countries increased significantly . The military successes of each
warring side were often a major asset in their diplomatic courtship of Bulgaria . Thus when Przemyśl fell and the Anglo - French landed in the Dardanelles ,
Radoslavov expressed greater interest in negotiations with the Entente . The leading role of Britain in the Gallipoli Campaign of 1915 made it a natural driving
force behind the revival of Entente attempts to acquire Bulgaria as an ally . The British realized that the key to winning Bulgaria was in Vardar Macedonia ,
and they suggested to Sazonov that Serbia should be prepared to cede the uncontested zone in exchange for Austrian territory . The Russian foreign minister
decided to stand behind this proposition , even though he found it rather vague , as long as it could turn Bulgaria against the Ottoman Empire .
</item 19>

<item 20>
France’s conduct during the Balkan Wars weakened its influence in Bulgaria, leaving Russia to lead efforts to win Bulgarian support. Britain favored a neutral
Balkan alliance and refused to press Bulgaria’s neighbors to meet its territorial demands. To promote an Entente-backed Balkan League, it sent Liberal MPs Noel
and Charles Buxton to Bulgaria. They met Tsar Ferdinand and senior officials, who assured them of strict neutrality, then consulted opposition leaders including
Stamboliyski, Geshov and Sakaz
</item 20>
=== END ITEM id=9468f7b586bb5f0b ===

=== ITEM id=687a59c4e36c2234 ===
Gold sentences and facts:
Sentence 0: `` What a Friend We Have in Jesus '' is a Christian hymn originally written by Joseph M. Scriven as a poem in 1855 to comfort his mother who was living in Ireland while he was in Canada . Scriven originally published the poem anonymously , and only received full credit for it in the 1880s . The tune to the hymn was composed by Charles Crozat Converse in 1868 . William Bolcom composed a setting of the hymn .
  Fact 0.0: "What a Friend We Have in Jesus" is a Christian hymn.
  Fact 0.1: The hymn "What a Friend We Have in Jesus" was originally written by Joseph M. Scriven as a poem in 1855.
  Fact 0.2: Joseph M. Scriven wrote the poem to comfort his mother.
  Fact 0.3: Joseph M. Scriven's mother was living in Ireland while he was in Canada.
  Fact 0.4: Joseph M. Scriven originally published the poem anonymously.
  Fact 0.5: Joseph M. Scriven only received full credit for the poem in the 1880s.
  Fact 0.6: The tune of the hymn "What a Friend We Have in Jesus" was composed by Charles Crozat Converse in 1868.
  Fact 0.7: William Bolcom composed a setting of the hymn "What a Friend We Have in Jesus".

Retrieved items:
<item 1>
What a Friend We Have in Jesus
In some settings , the lyrics have been matched to other tunes such as the Welsh `` Calon Lân '' ( originally wedded to the Welsh poem translated as `` A Pure
Heart '' ) . What a Friend We Have In Jesus Performed by the Onward Brass Band Problems playing this file ? See media help . Contents ( hide ) 1 Renditions 1.1
In Asia 2 In popular culture 3 Published versions 4 References 5 External links Renditions ( edit ) Washington Phillips , as `` Jesus Is My Friend '' ( 1928 ,
Columbia Records ) Bing Crosby ( 1951 , Beloved Hymns ) Rosemary Clooney ( 1959 , Hymns from the Heart , MGM Records ) Ella Fitzgerald with the Ralph Carmichael
Choir ( 1967 , Brighten the Corner ) Aretha Franklin ( 1972 , Amazing Grace ) Alan Price used the tune for his song `` Changes '' in the 1973 film O Lucky Man !
, which was reused in a Volkswagen commercial of the same name with Paula Hamilton in the 1980s .
</item 1>

<item 2>
What a Friend We Have in Jesus
External links ( edit ) Piano score ( pdf ) at Timeless Truths Text , MIDI , and piano score for `` What a Friend We Have in Jesus '' at HymnSite.
</item 2>

<item 3>
What a Friend We Have in Jesus
wikipedia.org/w/index.php?title=What_a_Friend_We_Have_in_Jesus&oldid=831327264 '' Categories : 1928 songs Canadian Christian hymns Columbia Records singles Glen
Campbell songs Mississippi John Hurt songs Pace Jubilee Singers songs Songs about Jesus Washington Phillips songs Hidden categories : Articles with hAudio
microformats Articles containing Japanese - language text Articles with trivia sections from February 2018 All articles with trivia sections Talk Contents About
Wikipedia Wikisource 日本 語 Norsk Svenska 中文 Edit links This page was last edited on 20 March 2018 , at 00 : 54 . Text is available under the Creative Commons
Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a
registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 3>

<item 4>
What a Friend We Have in Jesus
`` Merciful '' ) , which is what it is best known by . In 1910 , Daisui Sugitani re-wrote the lyrics in Japanese and changed the title to `` Hoshi no Yo '' ( 星
の 界 , lit . `` World of Stars '' ) . Another version was written by Ryūkō Kawaji with the title `` Hoshi no Sekai '' ( 星 の 世界 , lit . `` World of Stars '' ) .
It is also known by the title `` Tsumitoga o Ninou '' ( つみ と が を に の う , lit . `` To Bear Sin '' ) . The hymn is popular at wedding ceremonies in Japan . In
Indonesia , the hymn is known as `` Yesus Kawan yang Sejati '' and is sung in Indonesian or Batak ( the indigenous language of North Sumatra ) in Manado ,
Maluccan , and Protestant churches ( around 6 % of the population ) .
</item 4>

<item 5>
What a Friend We Have in Jesus
Jump up ^ George Washington Phillips : Jesus Is My Friend at AllMusic . Retrieved August 24 , 2015 . Jump up ^ `` Volkswagen Golf -- Paula Hamilton -- 1987 --
UK Advert '' . Retro Commercials . March 13 , 2010 . Retrieved September 26 , 2011 . Jump up ^ `` Pure Hymns overview '' . Allmusic . Retrieved July 4 , 2010 .
Jump up ^ `` Monty Alexander UPLIFT 2 '' . Jazz Legacy Productions . Retrieved January 11 , 2014 . Jump up ^ `` Itsukushimi Fukaki song sheet '' ( PDF ) .
Retrieved 2007 - 07 - 16 . ^ Jump up to : `` 312 : What a Friend We Have in Jesus '' . Retrieved 2008 - 03 - 19 . Jump up ^ Christhiya Keerthanangal ( Christian
Hymns ) . 2007 . Hymn 173 . External links ( edit ) Piano score ( pdf ) at Timeless Truths Text , MIDI ,
</item 5>

<item 6>
What a Friend We Have in Jesus
The tune was in the labor protest movement due to its wide popularity . `` Dump the Bosses Off Your Backs '' ( words by John Brill ) was published in the IWW ``
Little Red Songbook '' and has been recorded by dozens of artists including Utah Phillips , Anne Feeney , and Joe Glazer . A Norwegian version was used in the
film Trollhunter . Published versions ( edit ) Rise Up Singing , page 98 The Lutheran Hymnal , hymn # 457 References ( edit ) Wikisource has original text
related to this article : What a Friend We Have in Jesus Jump up ^ `` What a Friend We Have in Jesus '' . Retrieved 2007 - 05 - 03 . Jump up ^ Polack , W.G. (
1941 ) . Handbook to the Lutheran Hymnal . St. Louis : Concordia . p. 323 . Jump up ^ `` Washington Phillips discography '' . wirz.de . Retrieved August 24 ,
2015 . Jump up ^ George Washington Phillips : Jesus Is My Friend at AllMusic .
</item 6>

<item 7>
What a Friend We Have in Jesus
What a Friend We Have in Jesus - wikipedia What a Friend We Have in Jesus Jump to : navigation , search `` What a Friend We Have in Jesus '' Song Genre Hymn
Composer ( s ) Charles C. Converse ( 1868 ) Lyricist ( s ) Joseph M. Scriven ( 1855 ) `` What a Friend We Have in Jesus '' is a Christian hymn originally
written by Joseph M. Scriven as a poem in 1855 to comfort his mother who was living in Ireland while he was in Canada . Scriven originally published the poem
anonymously , and only received full credit for it in the 1880s . The tune to the hymn was composed by Charles Crozat Converse in 1868 . William Bolcom composed
a setting of the hymn . The hymn also has many versions with different lyrics in multiple languages . The Handbook to the Lutheran Hymnal notes , `` In spite of
the fact that this hymn , with its tune , has been criticized as being too much on the order of the sentimental gospel type , its popularity remains strong ,
and the hymn retains a place in modern hymnals . ''
</item 7>

<item 8>
What a Friend We Have in Jesus
It is translated as `` Preethi gala mana Yesu '' and it is listed in the Andhra Kraisthava Keerthanalu ( Andhra Christian hymnals ) as hymn No. 407 . In India ,
the hymn sung in Konkani , `` Dulob Jezu '' , was translated by Felix Paul Noronha of Mangalore . In popular culture ( edit ) This section indiscriminately
collects miscellaneous information . Please compress this material to remove any irrelevant or unimportant information . ( February 2018 ) A version was sung
during World War I with the line `` When this bloody war is over '' in place of the original title . The tune was used in the 1969 film , Oh ! What a Lovely War
with the title `` When This Lousy War Is Over '' . The tune was used in Alan Price 's song Changes , which was written for the 1973 film O Lucky Man ! and later
became a hit when used in the 1987 Volkswagen Golf television commercial . The tune was in the labor protest movement due to its wide popularity .
</item 8>

<item 9>
What a Friend We Have in Jesus
and piano score for `` What a Friend We Have in Jesus '' at HymnSite.com `` What a Friend We Have in Jesus '' Mp3 and lyrics ( hide ) Washington Phillips
Original Columbia 78 rpm records ( chronological ) `` Lift Him Up That 's All '' / `` Take Your Burden to the Lord and Leave It There '' `` Denomination Blues
-- Part 1 '' / `` Denomination Blues -- Part 2 '' `` Mother 's Last Word to Her Son '' / `` Paul and Silas in Jail '' `` What Are They Doing in Heaven Today ''
/ `` Jesus Is My Friend '' `` I Am Born to Preach the Gospel '' / `` Train Your Child '' `` A Mother 's Last Word to Her Daughter '' / `` I 've Got the Key to
the Kingdom '' `` I Had a Good Father and Mother '' / `` The Church Needs Good Deacons '' Later song releases `` You Ca n't Stop a Tattler -- Part 1 '' `` You
Ca n't Stop a Tattler -- Part 2 '' Related articles List of songs ( with recording & catalogue details ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 9>

<item 10>
What a Friend We Have in Jesus
Glen Campbell ( 1989 , Favorite Hymns ) Driving Miss Daisy ( 1989 ) sung at Little Friendship Baptist Church in Atlanta , Georgia Ike & Tina Turner ( 1974 , The
Gospel According to Ike & Tina ) The John Tesh Project ( 2000 , Pure Hymns ) Amy Grant recorded it as part of the medley `` What a Friend We Have in Jesus / Old
Rugged Cross / How Great Thou Art '' on her 2002 studio album Legacy ... Hymns and Faith , and later included on her 2015 compilation album Be Still and Know
... Hymns & Faith . Alan Jackson ( 2006 , Precious Memories ) Brad Paisley ( 2008 , Play ) Ronnie Milsap ( 2009 , Then Sings My Soul ) Monty Alexander ( 2013 ,
Uplift 2 ) In asia ( edit ) In Japan , the hymn 's title was originally translated as `` Itsukushimi Fukaki '' ( いつくしみ 深き , lit . `` Merciful '' ) , which is
what it is best known by .
</item 10>
=== END ITEM id=687a59c4e36c2234 ===

=== ITEM id=1a684e8bcdf6f4d1 ===
Gold sentences and facts:
Sentence 0:  He won three singles titles and 26 doubles, including Australian Open 1978 (with Wojtek Fibak) and Australian Open 1980 and 1981, Roland Garros 1986 and also a runner-up in Australian Open 1985, all of them partnering fellow countryman Mark Edmondson.
  Fact 0.0: He won three singles titles.
  Fact 0.1: He won 26 doubles titles.
  Fact 0.2: He won the Australian Open 1978 doubles title with Wojtek Fibak.
  Fact 0.3: He won the Australian Open 1980 title with fellow countryman Mark Edmondson.
  Fact 0.4: He won the Australian Open 1981 title with fellow countryman Mark Edmondson.
  Fact 0.5: He won the Roland Garros 1986 title with fellow countryman Mark Edmondson.
  Fact 0.6: He was a runner-up at the Australian Open 1985 with fellow countryman Mark Edmondson.
  Fact 0.7: Mark Edmondson is a fellow countryman of his.
Sentence 1:  In his career, he won nine doubles titles, but no singles titles.
  Fact 1.0: In his career, he won nine doubles titles.
  Fact 1.1: In his career, he won no singles titles.

Retrieved items:
<item 1>
1994 Athens International – Doubles
Horacio de la Peña and Jorge Lozano were the defending champions, but did not participate this year.
</item 1>

<item 2>
1990 Canadian Open – Men's Doubles
Kelly Evernden and Todd Witsken were the defending champions but they competed with different partners that year, Evernden with Nicolás Pereira and Witsken with
Jorge Lozano.
</item 2>

<item 3>
Heather Watson
Heather Miriam Watson (born 19 May 1992) is a British tennis player and a Wimbledon Mixed Doubles Champion.

 She is a former British No.1 and current British No. 2 behind Johanna Konta.
</item 3>

<item 4>
1999 Copa Colsanitas – Doubles
The 1999 Copa Colsanitas – Doubles was the doubles event of the second edition of the Copa Colsanitas; a WTA Tier IV tournament and the most prestigious women's
tennis tournament held in Colombia and Hispanic America.

 Janette Husárová and Paola Suárez were the defending champions but only Suárez competed that year with Laura Montalvo.
</item 4>

<item 5>
Kim Warwick
Kim Warwick (born 8 April 1952) is an Australian former professional male tennis player who competed on the ATP Tour from 1970–1987 reaching the final of the
singles Australian Open in 1980.

 He defeated over 35 players ranked in the top 10 including Guillermo Vilas, Raul Ramerez, Vitas Gerulaitis, Jan Kodeš, Bob Lutz and Arthur Ashe.

 Warwick's career-high singles ranking was World No. 15, achieved in 1981.

 He won three singles titles and 26 doubles, including Australian Open 1978 (with Wojtek Fibak) and Australian Open 1980 and 1981, Roland Garros 1986 and also a
runner-up in Australian Open 1985, all of them partnering fellow countryman Mark Edmondson.

 Partnering with Evonne Goolagong, he won the French Open 1972, defeating Françoise Dürr and Jean-Claude Barclay in the final 6–2, 6–4.

 Evonne and Kim were finalists in 1972 at Wimbledon against Rosie Casals and Ilie Năstase who won 6–4, 6–4.
</item 5>

<item 6>
2014 Monterrey Open – Doubles
Tímea Babos and Kimiko Date-Krumm were the defending champions, but chose not to participate together.

 Babos played alongside Olga Govortsova, while Date-Krumm teamed up with Karolína Plíšková.

 The two teams were scheduled to meet in the semifinals, but Date-Krumm withdrew with a right leg injury.

<br>
</item 6>

<item 7>
1989 Volvo International – Doubles
Jorge Lozano and Todd Witsken were the defending champions but did not compete that year.
</item 7>

<item 8>
1988 Volvo International – Doubles
Jorge Lozano and Todd Witsken won in the final 6–3, 7–6 against Pieter Aldrich and Danie Visser.
</item 8>

<item 9>
1999 Copa Colsanitas – Singles
The 1999 Copa Colsanitas – Singles was the singles event of the second edition of the Copa Colsanitas; a WTA Tier IV tournament and the most prestigious women's
tennis tournament held in Colombia and Hispanic America.

 Paola Suárez was the defending champion but lost in the semifinals to Christína Papadáki.
</item 9>

<item 10>
Jorge Lozano
In Davis Cup play, represented Mexico for 15 years, 1981–1995, won 12 doubles matches, and lost 12 as well.

 He lost 11 singles matches, and won 8, making his overall win / loss record at the Davis Cup 20–23.

 Lozano won his first title at Forest Hills in 1988, with his partner Todd Witsken, and won his last at Athens in 1993.

 He resides in Guadalajara, Mexico where he directs a tennis academy for kids and also coaches the men and women tennis team at the University Tec de Monterrey.

 He is currently the captain of the Mexican Davis Cup Team.
</item 10>

<item 11>
1996 Nottingham Open – Singles
Javier Frana was the defending champion but lost in the first round to Marc-Kevin Goellner.
</item 11>

<item 12>
2012 Monterrey Open
The 2012 Monterrey Open was a women's tennis tournament played on outdoor hard courts.

 It was the 4th edition of the Monterrey Open and was an International tournament on the 2012 WTA Tour.

 It took place at the Sierra Madre Tennis Club in Monterrey, Mexico, from 20 to 26 February.

 Tímea Babos won the singles title.
</item 12>

<item 13>
1996 Abierto Mexicano de Tenis – Doubles
Javier Frana and Leonardo Lavalle were the defending champions but lost in the first round to Luis Lobo and Javier Sánchez.
</item 13>

<item 14>
Jorge Lozano
Jorge Lozano (born 17 May 1963 in San Luis Potosí) is a retired professional tennis player from Mexico.

 He reached his highest doubles ranking of World No. 4 in August 1988.

 His highest singles ranking was World No. 51, achieved the following month.

 During his career, he won two mixed doubles titles at the French Open: in 1990 with Arantxa Sánchez, and in 1988 with Lori McNeil.

 He reached the round of 16 in singles at the 1988 US Open and also the semifinal in doubles that same year.

 Qualified twice for the Doubles Masters at the Royal Albert Hall in London and reached the semifinals in 1988.

 In his career, he won nine doubles titles, but no singles titles.

 He turned professional in 1986, and in his career, he won $U.S.739,424 in prize money.

 He was the first player to be beaten by Pete Sampras in the main draw of a Grand Slam tournament, at the French Open in 1989.
</item 14>

<item 15>
Rossana de los Ríos
Rossana de los Ríos (born 16 September 1975) is a retired professional tennis player from Paraguay.

 She was born in the Paraguayan capital, Asunción, and now lives in Miami, USA, with her daughter Ana Paula Neffa de los Ríos and her husband Gustavo Neffa, a
retired Paraguayan Association football player who played for Boca Juniors.

 Rossana achieved a career high singles ranking of No. 51 on 12 September 2001, and No. 52 in doubles on the Sony Ericsson WTA Tour.

 De los Ríos played doubles with Grand Slam champions such as Maria Sharapova, Svetlana Kuznetsova, Arantxa Sánchez Vicario, as well as Jelena Janković and
Dinara Safina.

 Rossana is also a former world number one Junior player, having won the 1992 Roland Garros Juniors event.

 De los Ríos participated in six editions (1994, 2001, 2002, 2003, 2009 and 2010) of the Australian Open.
</item 15>

<item 16>
1990 Stockholm Open – Doubles
Jorge Lozano and Todd Witsken were the defending champions, but lost in the quarterfinals this year.
</item 16>

<item 17>
Rossana de los Ríos
She was the only female tennis representative for Paraguay in the 1992 and 2000 Olympic Games.
</item 17>

<item 18>
1999 Croatian Bol Ladies Open – Doubles
The 1999 Croatian Bol Ladies Open – Doubles was the doubles event of the sixth edition of the Croatian Bol Ladies Open, a WTA Tier IV tournament and the most
prestigious women's tennis tournament held in Croatia.

 Laura Montalvo and Paola Suárez were the defending champions, Montalvo having won the last three doubles competitions in Bol, but neither competed this year.
</item 18>

<item 19>
Paola Suárez
Paola Suárez (born 23 June 1976) is a retired professional tennis player from Argentina.

 She was one of the most prominent women's doubles players throughout the early and mid-2000s, winning eight Grand Slam titles, all of them with Virginia Ruano
Pascual, and holding the No. 1 doubles ranking for 87 non-consecutive weeks.

 She was also a singles semifinalist at the 2004 French Open.
</item 19>

<item 20>
Evonne Goolagong career statistics
This is a list of the main career statistics of Australian former tennis player Evonne Goolagong.

 During her career, which lasted from 1967 to 1983, Goolagong won seven singles titles at a Grand Slam event and was a runner-up on 11 occasions.

 In addition she won five Grand Slam doubles titles, partnering Margaret Court, Peggy Michel and Helen Gourlay, as well as one mixed doubles title with Kim
Warwick.

 In total she won 82 singles titles, 46 doubles titles and 4 mixed doubles titles.

 She achieved a No. 1 singles ranking for a two-week period in April–May 1976 although this was only officially recognized in 2007.

 She was a member of the Australian Federation Cup teams that won the cup in 1971, 1973 and 1974.
</item 20>
=== END ITEM id=1a684e8bcdf6f4d1 ===
