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

=== ITEM id=2c2dd2004b57e66b ===
Gold sentences and facts:
Sentence 0: "Steven the Sword Fighter" is the sixteenth episode of the first season of the American animated television series "Steven Universe". It is written by Joe Johnston and Jeff Liu.
  Fact 0.0: 'Steven the Sword Fighter' is the sixteenth episode of the first season of the American animated television series 'Steven Universe'.
  Fact 0.1: 'Steven the Sword Fighter' was written by Joe Johnston and Jeff Liu.
Sentence 1: "Steven Universe" is an American animated television series created by Rebecca Sugar. It is produced by Cartoon Network Studios and is the first Cartoon Network show to be created by a woman. The series focuses on the adventures of the Crystal Gems—magical alien warriors who protect the Earth from their own kind—and the humans they interact with in the fictional town of Beach City. It has received critical acclaim for the diversity and deep characterization of its characters; its portrayal of relationships, including queer relationships; and subversion of stereotypical gender norms, along with its art style, voice acting, music, and storytelling.
  Fact 1.0: Steven Universe is an American animated television series.
  Fact 1.1: Steven Universe was created by Rebecca Sugar.
  Fact 1.2: Steven Universe is produced by Cartoon Network Studios.
  Fact 1.3: Steven Universe is the first Cartoon Network show to be created by a woman.
  Fact 1.4: Steven Universe focuses on the adventures of the Crystal Gems.
  Fact 1.5: The Crystal Gems are magical alien warriors who protect the Earth from their own kind.
  Fact 1.6: Steven Universe focuses on the humans the Crystal Gems interact with.
  Fact 1.7: The Crystal Gems' human interactions take place in the fictional town of Beach City.
  Fact 1.8: Steven Universe has received critical acclaim for the diversity and deep characterization of its characters.
  Fact 1.9: Steven Universe has received critical acclaim for its portrayal of relationships, including queer relationships.
  Fact 1.10: Steven Universe has received critical acclaim for its subversion of stereotypical gender norms.
  Fact 1.11: Steven Universe has received critical acclaim for its art style, voice acting, music, and storytelling.

Retrieved items:
<item 1>
Scorpion Swamp
Scorpion Swamp is a single-player adventuring gamebook written by Steve Jackson (the American game designer, as opposed to the series co-creator), illustrated
by Duncan Smith and originally published in 1984 by Puffin Books. It forms part of Steve Jackson and Ian Livingstone's "Fighting Fantasy" series. It is the 8th
in the series in the original Puffin series (). It was the first "Fighting Fantasy" book to be written by an author other than the co-creators of the series.
</item 1>

<item 2>
Demon Thief
Demon Thief is a book in Darren Shan's "Demonata" series. Though it is the second book in the series, it is a prequel to "Lord Loss", the first book in the
series. The protagonist is also different from that of the first book. The narrator here is a new character called Kernel Fleck, as opposed to Grubbs Grady, the
protagonist of the first book. Demon Thief takes place about thirty years before "Lord Loss" so most of the characters from the first book did not appear,
though a few did. It was also actually the sixth book of the Demonata to be written, although it was the second released.
</item 2>

<item 3>
Karl Urban
Karl - Heinz Urban (born 7 June 1972) is a New Zealand actor. He has played Julius Caesar and Cupid in Xena: Warrior Princess and Hercules: The Legendary
Journeys, Éomer in the second and third installments of Peter Jackson's The Lord of the Rings trilogy, Munder in Ghost Ship, Kirill in The Bourne Supremacy,
Black Hat in Priest, John Grimm in Doom, William Cooper in Red, Gavin in Pete's Dragon, Vincent in The Loft, Vaako in the second and third installments of the
Riddick film series, Dr. Leonard ``Bones ''McCoy in Star Trek, Star Trek Into Darkness and Star Trek Beyond, and Judge Dredd in Dredd. He won acclaim for his
performances in New Zealand films The Price of Milk and Out of the Blue. He also played the main character John Kennex in the short - lived television series
Almost Human. He plays Skurge in the 2017 Marvel Studios film Thor: Ragnarok.
</item 3>

<item 4>
Stephen Trombley
Stephen Trombley (Born Star Lake, New York, 8 December 1954) is an American author, filmmaker and musician. He took British citizenship in 2003 and is a dual
national. He is president of the independent film and television production company Worldview Pictures.
</item 4>

<item 5>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 5>

<item 6>
Steven the Sword Fighter
"Steven the Sword Fighter" is the sixteenth episode of the first season of the American animated television series "Steven Universe". It is written by Joe
Johnston and Jeff Liu.
</item 6>

<item 7>
List of Steven Universe characters
"Steven Universe" is an American animated television series created by Rebecca Sugar. It is produced by Cartoon Network Studios and is the first Cartoon Network
show to be created by a woman. The series focuses on the adventures of the Crystal Gems—magical alien warriors who protect the Earth from their own kind—and the
humans they interact with in the fictional town of Beach City. It has received critical acclaim for the diversity and deep characterization of its characters;
its portrayal of relationships, including queer relationships; and subversion of stereotypical gender norms, along with its art style, voice acting, music, and
storytelling.
</item 7>

<item 8>
Super Chinese Fighter EX
Super Chinese Fighter EX is a fighting video game for the Game Boy Color released by Culture Brain in 1999. It is part of the "Super Chinese" series and is the
final "Fighter" game in the series.
</item 8>

<item 9>
Cosmo's Cosmic Adventure
Cosmo's Cosmic Adventure: Forbidden Planet is a video game programmed by Todd Replogle and published by Apogee Software. It is a two-dimensional side-scrolling
platform game. Its working titles were "The Adventures of Zonk" and "Cosmo Kid from Space", but Stephen Hornback ultimately gave it the final name. The game was
released in mid March 1992 on the DOS platform.
</item 9>

<item 10>
The Book of Bond
The Book of Bond or, Every Man His Own 007 is a book by Kingsley Amis which was first published by Jonathan Cape in 1965. For this work, Amis used the pseudonym
Lt.-Col. William ("Bill") Tanner. In Ian Fleming's James Bond novels, Bill Tanner is M's chief of staff and a recurring character throughout the series.
</item 10>

<item 11>
Little Samson
Little Samson, known in Japan as , is a 1992 action platformer video game developed by Takeru and published by Taito Corporation for the Nintendo Entertainment
System.
</item 11>

<item 12>
Dale Horvath
Dale Horvath is a fictional character from the comic book series The Walking Dead and is portrayed by Jeffrey DeMunn in the American television series of the
same name. The character's death in the latter half of the second season of the show marks a significant departure from the comics, where Dale survived much
longer. In both media, he is shown to be the group's primary moral center.
</item 12>

<item 13>
The Loud House
Lynn Loud, Sr. (voiced by Brian Stepanek) -- He is the father of the Loud children. His whole face is unseen until ``11 Louds a Leapin '. ''Lynn Sr. often
breaks up fights between his children before it goes too far. In addition, Lynn Sr. does all the cooking in the family as he dreams of being a chef and open his
own restaurant someday. In`` Along Came a Sister'', it is revealed that he has a fear of spiders like Leni. In ``Anti-Social, ''it is revealed that he has a
band called the Clang with Kotaro.
</item 13>

<item 14>
The Silver Sword
The Silver Sword is a novel by Ian Serraillier, a children's classic, first published in the UK in 1956 by Jonathan Cape and then by Puffin Books in 1960. It
had also been published in the US under the title Escape From Warsaw. The story is based upon fact, although fictional names are given to a few of the places
mentioned. The account of the Red Army on the march is derived from eye-witness accounts in Jan Stransky's "East Wind over Prague". "The Silver Sword" has been
adapted for television and radio.
</item 14>

<item 15>
Steve Smith (American Dad!)
Steven Anita ``Steve ''Smith is a fictional character in the animated television series American Dad!, voiced by Scott Grimes. He is Stan and Francine Smith's
only son and Hayley's younger brother as well as the youngest of the series' six main characters.
</item 15>

<item 16>
Mandel Karlsson
Mandel Karlsson, also known as 91:an Karlsson or simply 91:an, is a Swedish comic book character and the main protagonist in the comic strip series "" (Eng: "№
91"). He was created in 1932 by Rudolf Petersson. The series is now published in its own bi-weekly comic book, "", and also as a single strip in the popular
weekly women's magazine "Året Runt".
</item 16>

<item 17>
Marty McFly
Martin Seamus ``Marty ''McFly is a fictional character and the main protagonist of the Back to the Future trilogy. He is portrayed by actor Michael J. Fox.
Marty also appears in the animated series, where he was voiced by David Kaufman. In the videogame by Telltale Games, he is voiced by A.J. Locascio; in addition,
Fox voiced Marty's future counterparts at the end of the game. In 2008, Marty McFly was selected by Empire magazine as the 12th Greatest Movie Character of All
Time.
</item 17>

<item 18>
Isildur
Isildur is a fictional character in J. R. R. Tolkien's legendarium. He appears in the author's books "The Lord of the Rings", "The Silmarillion", and
"Unfinished Tales".
</item 18>

<item 19>
Celeste (video game)
Noel Berry (Skytorn) and Matt Thorson (TowerFall) created a prototype of Celeste in four days during a game jam, now named Celeste Classic. The result was a
difficult platformer with 30 levels for the Pico-8 fantasy video game console designed for speedrunning and precision reflexes. Kill Screen noted that the game
was a departure from Thorson's TowerFall, and had more in common with the game mechanics of his older games and Super Mario Maker work. The developers also took
inspiration from difficult, Super Nintendo-era platformers. Berry and Thorson developed the game into a standalone release with over 200 rooms spread between
eight chapters. They livestreamed parts of their development process on Twitch. The game was also demoed at the 2016 PAX West Indie Megabooth. Celeste released
on Nintendo Switch, PlayStation 4, Xbox One, Windows, Linux and macOS on January 25, 2018. The original Pico-8 prototype is included in the game as an
unlockable minigame. The game will eventually receive a limited collector's edition.
</item 19>

<item 20>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 20>

<item 21>
List of American Dad! characters
Steve ultimately tricks Barry into taking his medication, reverting him back to his usual self. This facet of his personality is hinted at when he helps Snot
and Toshi beat up a drugged Steve and screams that they should kill Steve's whole family. Barry describes his parents as ignorant and implies that they engage
in bondage sex play and smoke pot. Other statements about his parents imply that they abuse him or are negligent, making him sleep in their basement and often
forgetting he is their son (and that they even have a son).
</item 21>

<item 22>
Wil Wheaton
Richard William Wheaton III (born July 29, 1972) is an American actor, blogger, voice actor and writer. He portrayed Wesley Crusher on the television series
Star Trek: The Next Generation, Gordie Lachance in the film Stand by Me, Joey Trotta in Toy Soldiers and Bennett Hoenicker in Flubber. Wheaton has also appeared
in recurring roles as Aqualad in Teen Titans, Cosmic Boy on the Legion of Super Heroes and Mike Morningstar / Darkstar in the Ben 10 universe. He has also
regularly appeared as a fictionalized version of himself on the CBS sitcom The Big Bang Theory and in the roles of Fawkes on The Guild, Colin Mason on Leverage
and Dr. Isaac Parrish on Eureka. Wheaton is also the host and co-creator of the YouTube board game show TableTop.
</item 22>

<item 23>
Big Mouth (TV series)
Nick Kroll as: Nick Birch, an adolescent boy, with a mother named Diane who babies him and father named Elliot who overshares. He also has an older brother
named Judd and a sister named Leah. Maurice the Hormone Monster, a wild thing - type monster who follows Andrew around and is responsible for his brooding
sexual desires, which frequently occur at inappropriate moments. Coach Steve, the middle school gym class teacher, who is incompetent and overly talkative,
often trying to get his colleagues -- or even the students -- to hang out (often to no avail). It is heavily implied that the coach may be mentally disabled.
Kroll also voices Lola, Lady Liberty, a ladybug, Joe Walsh, the ghosts of Picasso and Richard Burton, and Sylvester Stallone.
</item 23>

<item 24>
Jamieson Price
Jamieson Kent Price (born April 28, 1961) is an American voice actor, best known for his deep and booming voice for numerous anime and video games. He is known
as the voice of Largo the Black Lion in "Tales of the Abyss", Iron Tager from the "BlazBlue" series, the Count of Monte Cristo in "Gankutsuou", Ovan in
".hack//G.U.", and Galbalan, the main villain of "" and Milton Grimm from "Ever After High". Price also had a part in the 2000 movie "The Patriot".
</item 24>

<item 25>
The Man with the Iron Fists
The Man with the Iron Fists is a 2012 American martial arts film directed by RZA and written by RZA and Eli Roth. The film stars RZA, Russell Crowe, Cung Le,
Lucy Liu, Byron Mann, Rick Yune, Dave Bautista, and Jamie Chung. Set in 19th century China, the story follows a series of lone warriors who are forced to unite
to defeat a common foe and save their home of Jungle Village.
</item 25>

<item 26>
Jay Johnston
Jay Johnston (born October 22, 1968) is an American actor and comedian best known for his work as a writer and cast member on the HBO sketch comedy series "Mr.
Show" and for playing the role of Officer Jay McPherson on "The Sarah Silverman Program".
</item 26>

<item 27>
Negan
Negan The Walking Dead character Negan in the comics (left), and as portrayed by Jeffrey Dean Morgan (right) in the television series First appearance Comic:
``Issue # 100 ''(2012) Television:`` Last Day on Earth'' (2016) Video game: Tekken 7 (2018) Created by Robert Kirkman Charlie Adlard Portrayed by Jeffrey Dean
Morgan Information Occupation Saviors Leader Spouse (s) Lucille Significant other (s) Sherry Amber several unnamed wives
</item 27>

<item 28>
Spry Fox
Spry Fox is a video game producing company headquartered in Seattle, United States, that was founded in 2010 by David Edery and Daniel Cook. The company
produced the games Triple Town, a freemium strategy puzzle game with city-building game elements for social networks and mobile devices; Steambirds, a strategy
flying game for mobile devices; Road Not Taken, a roguelike puzzle game; and co-created Realm of the Mad God with Wild Shadow Studios. When Wild Shadow Studios
was acquired by Kabam in June 2012, Spry Fox sold its stake in the game to Kabam as part of the deal.
</item 28>

<item 29>
Christopher Knights
Christopher Knights is an English voice actor, film editor and camera operator best known for providing the voice of Private the Penguin in Madagascar. He
worked on several DreamWorks films Shrek, Shrek 2, Shrek the Third and Shrek 4 - D. He started his filming career at Amblimation studios and worked on We're
Back! A Dinosaur's Story and Balto. When he joined DreamWorks he not only started his editing career but also his acting career. He worked on the Shrek series
as an associate editor and voice of the Three Blind Mice and Thelonious, Lord Farquad's Henchman. He worked many times with another English cameraman and voice
actor, Simon J. Smith.
</item 29>

<item 30>
Princess Fiona
Princess Fiona is a fictional main character who serves as the female lead in DreamWorks' animated Shrek film series. She made her first appearance in the first
film in the franchise, Shrek (2001), voiced by American actress Cameron Diaz.
</item 30>

<item 31>
Tōru Shinohara
He was born in Niihama, Ehime. After graduating from high school on March 1955, he started working at a factory in Osaka making car parts but quit after only
ten months. He studied manga via a mail-offered course and wrote to various manga magazines. In 1958 came his first commercially printed work "Fukumenhakushi"
(覆面博士) and he began his career as a manga artist.
</item 31>

<item 32>
Lord Loss
Lord Loss is the first novel in the "Demonata" series written by best-selling teenage horror author Darren Shan. It was originally published in the UK on 6 June
2005. Soon after, it appeared in Japan and America, where Shan's previous series, The Saga of Darren Shan, had sold millions. The novel is set in Ireland and is
told in present tense first person through Grubbs Grady, a child whose family are all chess players.
</item 32>

<item 33>
Gardens of the Moon
Gardens of the Moon is the first of ten novels in Canadian author Steven Erikson's high fantasy series the "Malazan Book of the Fallen". It was first published
in 1999 and was nominated for a World Fantasy Award.
</item 33>

<item 34>
The Crossovers
The Crossovers is a comic book series created in 2003 by Robert Rodi (writer), Mauricet (penciller #1-6) and Ernie Colón (inker), and published by CrossGen. The
comics are self-referential and multi-genre satire.
</item 34>

<item 35>
Shrek!
Shrek! is a picture book published in 1990 by American book writer and cartoonist William Steig, about a repugnant and monstrous green creature who leaves home
to see the world and ends up saving a princess. The name "Shrek" is the romanization of the Yiddish word שרעק, corresponding to German "" and meaning "fear" or
"fright", but also used as a common exclamation, often in the form "Oy Shrek!".
</item 35>

<item 36>
The Shadow of Saganami
The Shadow of Saganami is a science fiction novel by American writer David Weber, published in 2004. Set in the Honorverse, it has been billed as the first in
the "Saganami Island" series, spun off from the main Honor Harrington series. The book debuted at #16 on "The New York Times" best seller list for hardcover
fiction.
</item 36>

<item 37>
The Land of Stories
The Land of Stories is a series of children's fiction, adventure and fantasy books written by American author, actor and singer Chris Colfer. The first book,
The Wishing Spell, was released on July 17, 2012. The sixth and final book was published in July 2017. The books are described by Colfer as a ``modern day fairy
tale '', following twins Alex and Conner Bailey as they fall from the real world into a world full of fairy tales they have only ever read about before and
discover there is more to this world than meets the eye.
</item 37>

<item 38>
List of Adventures in Odyssey characters
John Avery Whittaker, voiced by Hal Smith (1987 -- 1994), Paul Herlinger (1996 -- 2008), and Andre Stojka (2009 -), often known as ``Whit, ''is the main
fictional character of Adventures in Odyssey and the namesake of Odyssey's most famous attraction, Whit's End. He is viewed as a spiritual Christian leader to
the children, and adults also, in Odyssey. He was originally voiced by Hal Smith, but after Smith's death in 1994, the character of Whit left Odyssey to lead an
archaeological mission in Israel for the Universal Press Foundation. Whit returned to Odyssey in 1996; he had been voiced by Paul Herlinger until 2008. Andre
Stojka took the role following Herlinger's retirement. This is the second character voiced by Stojka that was previously voiced by Hal Smith (the first being
Owl from Disney's Winnie the Pooh franchise, with Stojka having voiced the character from 1997 to 2006).
</item 38>

<item 39>
Excalibur
In Arthurian romance, a number of explanations are given for Arthur's possession of Excalibur. In Robert de Boron's Merlin, the first tale to mention the
``sword in the stone ''motif, Arthur obtained the British throne by pulling a sword from an anvil sitting atop a stone that appeared in a churchyard on
Christmas Eve. In this account, the act could not be performed except by`` the true king,'' meaning the divinely appointed king or true heir of Uther Pendragon.
This sword is thought by many to be the famous Excalibur, and its identity is made explicit in the later Prose Merlin, part of the Lancelot - Grail cycle. This
version also appears in the 1938 Arthurian novel The Sword in the Stone by British author T.H. White, and the Disney adaptation. They both quote the line from
Thomas Malory in the 15th century; ``Whoso Pulleth Out This Sword of this Stone and Anvil, is Rightwise King Born of all England ''. The challenge of drawing a
sword from a stone also appears in the Arthurian legends of Galahad, whose achievement of the task indicates that he is destined to find the Holy Grail,
</item 39>

<item 40>
Ten Silver Coins
Ten Silver Coins: The Drylings of Acchora is a young adult novel written by Andrew Kooman. It is a fantasy novel and its protagonist is Jill Strong. "Ten Silver
Coins" was Kooman's debut novel. Kooman wrote the majority of the book in 2004 while working in Asia. It is the first novel in a three-novel series.
</item 40>

<item 41>
Steven Zirnkilton
Steven M. Zirnkilton (born Stephen Morgan Zirnkilton; August 18, 1958) is an American voice - over actor and former politician from Maine. Zirnkilton is known
for providing the opening narration of all US shows in the Law & Order franchise. He received the job after he was originally hired by series creator Dick Wolf
for a small part on Law & Order.
</item 41>

<item 42>
Zorro and Son
Zorro and Son is an American television Western based on the character Zorro that aired on CBS. Created by Walt Disney Television, the series stars Henry Darrow
as Zorro (Don Diego) and Paul Regina as his son Zorro Jr. (Don Carlos).
</item 42>

<item 43>
Walker, Texas Ranger
Name Portrayed by Occupation Seasons Pilot 5 6 7 8 Cordell Walker Chuck Norris Texas Ranger Main James Trivette Clarence Gilyard Texas Ranger Main Alexandra
Cahill Sheree J. Wilson Assistant District Attorney Main CD Parker Gailard Sartain former Texas Ranger, bar owner Main Noble Willingham Main Raymond Firewalker
Floyd Westerman, Apesanahkwat Walker's uncle Main Guest Trent Malloy Jimmy Wlcek karate instructor, private detective Recurring Main Carlos Sandoval Marco
Sanchez police detective Recurring Main Francis Gage Judson Mills Texas Ranger Main Sydney Cooke Nia Peeples Texas Ranger Main
</item 43>

<item 44>
Stephen Russell
Stephen Russell is an American actor, writer, theater director, and voice actor best known for his voice acting in the "Thief" video game series as the
protagonist Garrett and the Mister Handys in the "Fallout" series.
</item 44>

<item 45>
Terminator (character)
Cyberdyne Systems Series T-800 / T-850 Model 101, or "The Terminator", is a fictional character from the "Terminator" franchise portrayed by both Arnold
Schwarzenegger and numerous actor stand-ins digitally overlaid with Schwarzenegger's likeness. The Terminator itself is part of a series of machines created by
Skynet for infiltration-based assassination missions, and while an android for its appearance resembling a human, it is described as a cybernetic organism
consisting of living tissue over a robotic endoskeleton.
</item 45>

<item 46>
Big Giant Swords
Big Giant Swords is an American television series that premiered on January 13, 2015 on the Discovery Channel. The program follows sword maker Michael "Irish
Mike" Craughwell as he and his associates create custom oversized swords from scratch for his clients. Episodes focus on the creation process of one or two
commissioned weapons as the team attempts to complete them to the customer's satisfaction in a set time period.
</item 46>

<item 47>
Small Soldiers
Small Soldiers is a 1998 American science fiction war film, directed by Joe Dante and starring Kirsten Dunst and Gregory Smith, and the voices of Frank Langella
and Tommy Lee Jones. It revolves around a conflict between two factions of sentient action figures, the Gorgonites and the Commando Elite. When an adolescent
brings the Gorgonites to his home, he and those around him become targeted by the Commando Elite, who are programmed to eliminate the Gorgonites and their
allies. Frank Langella and Tommy Lee Jones who co-star, are the voices of the leaders of the Gorgonites and the Commando Elite, respectively.
</item 47>

<item 48>
The Revenge of the Shadow King
The Revenge of the Shadow King is the first volume of three books in the Grey Griffins series written in collaborative writing by American authors Derek Benz
and J.S. Lewis, and published by Orchard Books, an imprint of Scholastic Inc. The book follows the story of four friends who form The Order of the Grey Griffin.
</item 48>

<item 49>
A Series of Unfortunate Events (TV series)
Presley Smith as Sunny Baudelaire, the infant child of the Baudelaires with unnaturally strong teeth. Tara Strong provides Sunny's babbling sound effects, the
meaning of which is often translated in subtitles.
</item 49>

<item 50>
List of American Dad! characters
Barry Robinson (voiced by Eddie Kaye Thomas for the normal voice, Craig Ferguson for the evil voice) -- Steve's morbidly obese friend, who has an inarticulate,
strident, and sloppy vocal quality. Stan disdains Barry, often impulsively yelling insults at him about his weight without even knowing why. Like Snot, Barry
can speak Klingon and seems to be able to read Quenya. Barry apparently has a fetish for Miss Piggy. His borderline mentally retarded and innocent personality
is the result of powerful anti-psychotic pills. In ``one episode ''after stopping his medication regimen, Barry turns into a deranged and demonic mastermind,
speaking in a low - pitched voice`` like Gary Oldman'', framing Steve for the destruction of Stan's beloved commemorative plates. Barry did this in an attempt
to replace Steve within his immediate family. Barry's madness grows worse over the episode, culminating with him trying to eliminate everyone that might get
between himself and Stan. Steve ultimately tricks Barry into taking his medication, reverting him back to his usual self.
</item 50>

<item 51>
Clancy Brown
Clarence J. ``Clancy ''Brown III (born January 5, 1959) is an American actor and voice actor known for his roles as the Kurgan in the fantasy film Highlander
(1986), Captain Byron Hadley in the prison drama film The Shawshank Redemption (1994) and Brother Justin Crowe in the television series Carnivàle (2003 --
2005). Brown has also provided his voice to many films, television series, and video games, including Lex Luthor in various media, Doctor Neo Cortex in the
Crash Bandicoot video game series, and Mr. Krabs in the animated series SpongeBob SquarePants.
</item 51>

<item 52>
Dynamite Dan
Dynamite Dan is a platform game written by Rod Bowkett for the ZX Spectrum and published by Mirrorsoft in 1985. It was ported to the Amstrad CPC, Commodore 64,
and MSX.
</item 52>

<item 53>
Tim Credeur
Timothy Wallace Credeur II (born July 9, 1977) is a retired American mixed martial artist. He was a cast member of SpikeTV's "The Ultimate Fighter 7" and was
defeated by fellow cast member Jesse Taylor in the semi-finals. He was then brought back into the competition following the disqualification of Taylor. He
fought C.B. Dollaway for a spot in the finals and lost to Dollaway via decision.
</item 53>

<item 54>
Freeway Fighter
Freeway Fighter is a single-player roleplaying gamebook written by Ian Livingstone, illustrated by Kevin Bulmer and originally published in 1985 by Puffin
Books. It was later republished by Wizard Books in 2005. It forms part of Steve Jackson and Ian Livingstone's "Fighting Fantasy" series. It is the 13th in the
series in the original Puffin series () and 23rd in the modern Wizard series ().
</item 54>

<item 55>
The Master Gunfighter
The Master Gunfighter is a film released in 1975 in Panavision, written and produced by Tom Laughlin, who also played the lead as Finley. "The Master
Gunfighter" is mainly a remake of the 1969 Japanese film "Goyokin", although the story revolves around a true incident in the early 1800s involving massacred
Indians that occurred in the vicinity of Goleta, California.
</item 55>

<item 56>
King Ezekiel
King Ezekiel is a fictional character from the comic book series The Walking Dead and the television series of the same name, where he is portrayed by Khary
Payton.
</item 56>

<item 57>
Conan the Barbarian (1982 film)
Ideas for a Conan film were proposed as early as 1970; Pressman and associate producer Edward Summer began a concerted effort to get the film made in 1975. It
took them two years to obtain the film rights, after which they recruited Schwarzenegger for the lead role and Oliver Stone to draft a script. Pressman lacked
capital for the endeavor, and in 1979, after having his proposals for investments rejected by the major studios, he sold the project to Dino De Laurentiis.
Milius was appointed as director and he rewrote Stone's script. The final screenplay integrated scenes from Howard's stories and from films such as Kwaidan and
Seven Samurai. Filming took place in Spain over five months in the regions around Madrid and Almería. The sets, designed by Ron Cobb, were based on Dark Age
cultures and Frank Frazetta's paintings of Conan. Milius eschewed optical effects, preferring to realize his ideas with mechanical constructs and optical
illusions.
</item 57>

<item 58>
Victor Heck
Victor Heck (born David Nordhaus, July 20, 1967 in St. Louis, Missouri) is an American editor and horror fiction author whose novels and short stories are
published under his pen name. He is the former owner/operator of DarkTales Publications. In 1999, Heck’s "The Asylum Volume 1: The Psycho Ward" was nominated
for the British Fantasy Award for Best Anthology.
</item 58>

<item 59>
Cellius
Cellius (株式会社セリウス "Kabushiki-Gaisha Seriusu"), located in Shibuya, Tokyo, was a computer game developer founded in 2007 as a venture between Sony and Bandai
Namco Holdings. The aim of the company is to "help take share from Microsoft Corp. and Nintendo Co." Sony hopes that the company will make up for the losses it
made during quarter two of its financial year. 'Father of the PlayStation' Ken Kutaragi was announced as CEO.
</item 59>

<item 60>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 60>

<item 61>
Don Frye
Born of Irish, Scottish and Pennsylvania Dutch descent, Don Frye began wrestling at Buena High School in Sierra Vista, Arizona then in college for Arizona State
University in 1984, where he was trained by fellow future Ultimate Fighting Championship legend, then assistant wrestling coach, Dan Severn. In 1987, he won the
freestyle and Greco-Roman events during an Olympic qualifier. A year later, he transferred to Oklahoma State University–Stillwater, where he encountered another
future UFC star amongst his teammates: Randy Couture.
</item 61>

<item 62>
A Crown of Swords
A Crown of Swords is a fantasy novel by American author Robert Jordan, the seventh book of "The Wheel of Time". It was published by Tor Books and released on
May 15, 1996. "A Crown of Swords" consists of a prologue and 41 chapters.
</item 62>

<item 63>
Conan the Barbarian (1982 film)
Schwarzenegger performed most of his own stunts, and two types of swords, costing $10,000 each, were forged for his character. The editing process took over a
year and several violent scenes were cut.
</item 63>

<item 64>
Derek Drymon
Derek Drymon (born November 19, 1968) is an American writer, storyboard artist, television director, executive producer, and supervising producer. He has worked
on numerous animated cartoon productions of the 1990s and 2000s, best known for his work on "Rocko's Modern Life", "SpongeBob SquarePants" and "Adventure Time".
</item 64>

<item 65>
Jesse Alexander
Jesse Alexander is an American television writer and producer. He was a co-executive producer and writer on "Heroes". Originally from Santa Barbara, California,
Alexander attended Sarah Lawrence College and AFI Conservatory. At Sarah Lawrence, he befriended J. J. Abrams, his collaborator on a number of projects.
</item 65>

<item 66>
Cosmic Boy
BULLET::::- Cosmic Boy, along with Saturn Girl and Lightning Lad, made his live-action debut in the eleventh episode of the eighth season of the CW series
"Smallville", portrayed by actor Ryan Kennedy. In the episode, Rokk is seen as the silent leader type. The most determined of the group, Rokk comes the closest
to killing Chloe Sullivan, only to be stopped by Clark Kent, who informs Rokk that any Legion inspired by him should never resort to murder. When the group does
defeat Brainiac by extracting him from Chloe - Rokk playing a crucial role as he magnetically extracts the particles of Brainiac from her body - Rokk changes
the Legion rules accordingly. Just before he leaves, Rokk warns Clark of the days ahead, telling him to be careful. Though mainly referred to as Rokk, Lightning
Lad calls him "Cos" at one point in the episode. He later returns in the season finale to give Clark a new Legion ring after his was destroyed in "Infamous" and
warns him that nothing can stop Doomsday from killing him. He gives Clark the ring and tells him to send Doomsday to the future, as the Legion is prepared to
fight him there.
</item 66>

<item 67>
The Fortunes of Brak
The Fortunes of Brak is a collection of fantasy short stories by American writer John Jakes featuring his sword and sorcery hero Brak the Barbarian. It includes
all Brak stories not previously gathered into the earlier books in the series.
</item 67>

<item 68>
Iron Man
After issue # 99 (March 1968), the Tales of Suspense series was renamed Captain America. An Iron Man story appeared in the one - shot comic Iron Man and
Sub-Mariner (April 1968), before the ``Golden Avenger ''made his solo debut with Iron Man # 1 (May 1968). The series' indicia gives its copyright title Iron
Man, while the trademarked cover logo of most issues is The Invincible Iron Man. Artist George Tuska began a decade long association with the character with
Iron Man # 5 (Sept. 1968). Writer Mike Friedrich and artist Jim Starlin's brief collaboration on the Iron Man series introduced Mentor, Starfox, and Thanos in
issue # 55 (Feb. 1973). Friedrich scripted a metafictional story in which Iron Man visited the San Diego Comic Convention and met several Marvel Comics writers
and artists. He then wrote the multi-issue`` War of the Super-Villains'' storyline which ran through 1975.
</item 68>

<item 69>
Iron Man
After issue # 99 (March 1968), the Tales of Suspense series was renamed Captain America. An Iron Man story appeared in the one - shot comic Iron Man and
Sub-Mariner (April 1968), before the ``Golden Avenger ''made his solo debut with The Invincible Iron Man # 1 (May 1968). The series' indicia gives its copyright
title Iron Man, while the trademarked cover logo of most issues is The Invincible Iron Man. Artist George Tuska began a decade long association with the
character with Iron Man # 5 (Sept. 1968). Writer Mike Friedrich and artist Jim Starlin's brief collaboration on the Iron Man series introduced Mentor, Starfox,
and Thanos in issue # 55 (Feb. 1973). Friedrich scripted a metafictional story in which Iron Man visited the San Diego Comic Convention and met several Marvel
Comics writers and artists. He then wrote the multi-issue`` War of the Super-Villains'' storyline which ran through 1975.
</item 69>

<item 70>
Chef (South Park)
Jerome ``Chef ''McElroy is a cartoon character on the Comedy Central series South Park who was voiced by Isaac Hayes. A cafeteria worker at the local elementary
school in the town of South Park, Colorado, Chef is generally portrayed as more level - headed than the other adult residents of the town, and sympathetic to
the children. His guidance is often sought by the show's core group of child protagonists -- Eric Cartman, Stan Marsh, Kyle Broflovski, and Kenny McCormick --
as he is usually the only adult whom they consistently trusted. To an inadvertent fault, he frequently gives inappropriate advice, usually in the non sequitur
form of a lascivious soul song.
</item 70>

<item 71>
Bill Fagerbakke
William Mark Fagerbakke (/ ˈfeɪɡərbɑːki /; born October 4, 1957) is an American actor and voice actor. He is best known for his long - running roles as Patrick
Star in the animated series SpongeBob SquarePants and Michael ``Dauber ''Dybinski on the sitcom Coach. He also appeared in 12 episodes of the sitcom How I Met
Your Mother as Marshall Eriksen's father Marvin.
</item 71>

<item 72>
Jean-François Miniac
Jean-François Miniac (born 1967), better known under his pen name Solidor, is a French comic book creator (writer and artist). He was born in Paris born,
February 17, 1967, and lives in France.
</item 72>

<item 73>
Kröd Mändoon and the Flaming Sword of Fire
Kröd Mändoon and the Flaming Sword of Fire is a British-American comedic sword and sorcery series created by Peter A. Knight, co-produced by Hat Trick
Productions and Media Rights Capital for Comedy Central and BBC Two, which premiered on April 9, 2009 in the USA and on June 11 in the UK.
</item 73>

<item 74>
Mr. Lawrence
Douglas Lawrence Osowski, credited as Mr. Lawrence and sometimes Doug Lawrence, is an American voice actor, writer, director, comedian, and storyboard artist.
He is known for his work as a writer and actor for the animated series Rocko's Modern Life and SpongeBob SquarePants.
</item 74>

<item 75>
Shawn Swords
Jeffrey Shawn Swords (born December 27, 1973 in Ottawa, Ontario) is a Canadian basketball player. He played for Canada at the 2000 Summer Olympics.
</item 75>

<item 76>
Super Gem Fighter Mini Mix
Super Gem Fighter Mini Mix, released in Japan as , is a Japanese children's fighting video game released by Capcom in 1997 for the CPS II arcade system. It was
ported to the PlayStation (which retained the "Pocket Fighter" title for its American and European release), Sega Saturn, and WonderSwan (in Japan only), as
well as PlayStation 2 as a part of the "SFA"-themed compilation title, "Street Fighter Alpha Anthology".
</item 76>

<item 77>
Manu Bennett
Jonathan Manu Bennett (born 10 October 1969) is a New Zealand - Australian actor. He is primarily known for portraying characters in epic fantasy works, such as
Crixus in the TV series Spartacus, Allanon in The Shannara Chronicles, Slade Wilson / Deathstroke in Arrow, and Azog the Defiler in the Hobbit film trilogy.
</item 77>

<item 78>
Michael T. Scott
Michael T. Scott is an American comedy writer, animation director and creator of the Happy Fatties online cartoon series, which has been featured on several
notable web video sites including, YouTube, Dailymotion, Yahoo! Video, Openfilm, Animation World Network, Crackle, Aniboom, Funny or Die and Newgrounds.
</item 78>

<item 79>
Mark Schultz (comics)
Mark Schultz (; born June 7, 1955) is an American writer and illustrator of books and comics. His most widely recognized work is his self-created and owned
comic book series, "Xenozoic Tales," about a post-apocalyptic world where dinosaurs and other prehistoric creatures coexist with humans. He is also the current
writer of the "Prince Valiant" comic strip.
</item 79>

<item 80>
Aragorn
Aragorn II, son of Arathorn is a fictional character from J. R. R. Tolkien's legendarium. He is one of the main protagonists of "The Lord of the Rings". Aragorn
was a Ranger of the North, first introduced with the name Strider at Bree, as the Hobbits continued to call him throughout "The Lord of the Rings". He was
eventually revealed to be the heir of Isildur and rightful claimant to the thrones of Arnor and Gondor. He was also a confidant of Gandalf and an integral part
of the quest to destroy the One Ring and defeat the Dark Lord Sauron.
</item 80>

<item 81>
Zach McGowan
Zachary Brendan McGowan (born May 5, 1980) is an American film and television actor and voice - over artist. He is known for his roles in television series
Shameless as Jody, Agents of S.H.I.E.L.D. as Anton Ivanov / The Superior, Black Sails as Charles Vane, and The 100 as Roan. Other highlights include parts in
the films Terminator Salvation, The Hunt for Eagle One, and the sequel The Hunt for Eagle One: Crash Point. He guest - starred in the television series Numbers,
CSI: Miami, and Cold Case, with voice - over work for the Scream Awards, Animal Planet and the video games Tom Clancy's Ghost Recon: Future Soldier, Resident
Evil: Operation Raccoon City, and Iron Man.
</item 81>

<item 82>
Mount & Blade: With Fire & Sword
Mount & Blade: With Fire & Sword is a stand - alone expansion for the action role - playing video game Mount & Blade. The game is developed by Sich Studio and
TaleWorlds and was published by Paradox Interactive in Europe. The game and its storyline is loosely based on the novel With Fire and Sword by Henryk
Sienkiewicz, depicting Poland's 1648 - 51 war against Khmelnytsky Uprising in Ukraine, and its sequels dealing with the invasion of Poland by Sweden and with
Polish wars against the Ottoman Empire.
</item 82>

<item 83>
Super Smash Bros.
The gameplay objective differs from that of traditional fighters by aiming to knock opponents off of the stage instead of depleting life bars. The original
Super Smash Bros., released in 1999 for the Nintendo 64, had a small budget and was originally a Japan - only release, but its domestic success led to a
worldwide release. The series achieved even greater success with the release of Super Smash Bros. Melee, which was released in 2001 for the GameCube and became
the best - selling game on that system. A third installment, Super Smash Bros. Brawl, was released in 2008 for the Wii. Although HAL Laboratory has been the
developer of the first two titles, the third game was developed through the collaboration of several companies. The fourth and fifth installments, Super Smash
Bros. for Nintendo 3DS and Wii U, were released in 2014 for the Nintendo 3DS and Wii U, respectively. The 3DS installment was the first series title to be
released on a handheld platform.
</item 83>

<item 84>
Who Wants to Be a Superhero?
Who Wants to Be a Superhero? was a super hero genre reality TV series broadcast on the Sci Fi Channel produced by Nash Entertainment and POW! Entertainment. The
show was created by Stan Lee and Nash Entertainment. a junior version of the show was broadcast on BBC Two/CBBC in the UK.
</item 84>

<item 85>
Ultimate Adventures
Ultimate Adventures was a six-issue comic book, written by Ron Zimmerman and drawn by Duncan Fegredo, and published by Marvel Comics. It starred Hawk-Owl and
Woody, two characters who were purposefully designed as blatant parodies of Batman and Robin. At the time of its publication, it was the only Ultimate title to
introduce characters who were not explicitly based on pre-existing Marvel characters. ("Ultimate Spider-Man" followed suit with Geldoff and the series "Ultimate
X-Men" has since added the characters of Syndicate and Magician.)
</item 85>

<item 86>
Tundra Publishing
Tundra Publishing was a Northampton, Massachusetts-based comic book publisher founded by Kevin Eastman in 1990. The company was founded to provide a venue for
adventurous, creator-owned work by talented cartoonists and illustrators. Its publications were noted in the trade for their high production values, including
glossy paper stock, full-color printing, and square binding. Tundra was one of the earlier creator-owned companies, before the formation of Image Comics and
Dark Horse Comics' Legends imprint.
</item 86>

<item 87>
The Maxx
The Maxx is an American comic book series created by Sam Kieth in 1993 and originally published monthly by Image Comics, then collected in trade paperback by DC
Comic's Wildstorm imprint. Starting in November 2013, it has been republished by IDW with new colors and improved scans of the original artwork by Sam Kieth and
Jim Sinclair. The comic book, starring an eponymous purple hero, spawned an animated series on MTV. The first appearance of The Maxx was in "Primer" #5,
published by .
</item 87>

<item 88>
Dog with a Blog
The Voice of ``Stan ''(Stephen Full) is the James - Jennings family's new dog who blogs and talks. He keeps his secret of talking from Ellen and Bennett, and
the only people who know that Stan can talk are Avery, Tyler, Chloe, Karl, and Grandma James. Stan hates noisy pomeranians and has a deep love of poodles. It is
shown that Avery is his favorite child which is also based on the fact they talk to each other the most of the three kids. As shown in`` World of Woofcraft'',
he likes the game ``Realm of the Tower ''. Although at times he seems almost human, he is still a dog and has many dog qualities and is very sensitive about it.
Stan, while he does not like to admit it, is also part cat and blames the fact that his dog ancestor`` married'' his one cat ancestor because it was the 1970s.
Stan has a beloved toy monkey named Robert who is his companion. Grandma James found Robert while cleaning the family room and announced that the toy was so
disgustingly filthy, it was going straight to the trash.
</item 88>

<item 89>
Jason Paige
Jason Paige (born January 6, 1969) is an American singer, writer, record producer, stage, film, and television actor. Paige is best known for singing the first
theme song for the English version of the Pokémon television series.
</item 89>

<item 90>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Antonio Banderas as Burger Beard, the pirate who stole the Krabby Patty formula Matt Berry as the voice of Bubbles, a time - traveling dolphin
Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as the voice of Perch Perkins and other fish characters Nolan North as the voice of
Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 90>

<item 91>
Shadow Star
Shadow Star, known in Japan as , is a Japanese manga series created by Mohiro Kitoh, originally serialized in Kodansha's seinen magazine "Afternoon". The
Japanese name is an abbreviation of , which roughly translates to "Corpse of a Star; A Precious Child". In the United States, it was licensed by Dark Horse and
serialized in "Super Manga Blast!".
</item 91>

<item 92>
Power Rangers (film)
Saban Capital Group and Lionsgate announced the film in May 2014, with Roberto Orci originally attached to produce. Ashley Miller and Zack Stentz were hired to
write the film's script. Orci eventually left the project to work on Star Trek Beyond. On April 10, 2015, TheWrap reported that Dean Israelite was in
negotiations to direct the film. Israelite told IGN in an interview that the film would be "completely playful, and it needs to be really fun and funny. But
like Project Almanac, it's going to feel very grounded at the same time, and very contemporary and have a real edge to it, and a real gut to it, it's going to
be a fun, joyful [movie] but one that feels completely grounded in a real world, with real characters going through real things". Brian Tyler was brought on to
compose the film's music. Israelite has said that the film updates itself from the original series, being more character-driven and incorporating naturalism and
a grounded nature.
</item 92>

<item 93>
Dragon Knight 4
Dragon Knight 4 (ドラゴンナイト４) is an erotic role-playing video game developed by ELF Corporation and released only in Japan for several platforms between 1994 and
1997. In 1994, the game first became available for PC MS-DOS, NEC PC-9801 and X68000, with a censored version ported to the Super Nintendo Entertainment System
in 1996 and later to the PC-FX, PlayStation and Sega Saturn in 1997. It was also adapted into illustrated novels and an anime miniseries.
</item 93>

<item 94>
Pedrito el Drito
One of the most enduring characters in the history of Italian comics, Pedrito el Drito was created by Terenghi in 1952, making his first appearances as a naive
cowboy in the appendix to comic books "Forza John!" and "Rocky Rider". Promoted sheriff, in 1953 his stories started being regularly published on the comic
magazines "Il Monello" and "Intrepido". In the 1990s the comic series was published in "Corriere dei Piccoli" and "Lupo Alberto". In spite of its western
setting, the series was built as a humorous family saga based on the typical characters of an aggressive wife and a henpecked husband.
</item 94>

<item 95>
Robin (character)
Robin is the name of several fictional superheroes appearing in American comic books published by DC Comics. The character was originally created by Bob Kane,
Bill Finger, and Jerry Robinson, to serve as a junior counterpart to the superhero Batman. The character's first incarnation, Dick Grayson, debuted in Detective
Comics # 38 (April 1940). Conceived as a way to attract young readership, Robin garnered overwhelmingly positive critical reception, doubling the sales of the
Batman titles. The early adventures of Robin included Star Spangled Comics # 65 -- 130 (1947 -- 1952), which was the character's first solo feature. Robin made
regular appearances in Batman related comic books and other DC Comics publications from 1940 through the early 1980s until the character set aside the Robin
identity and became the independent superhero Nightwing. The team of Batman and Robin has commonly been referred to as the Caped Crusaders or Dynamic Duo.
</item 95>

<item 96>
Juggernaut (comics)
Juggernaut (Cain Marko) is a fictional character appearing in American comic books published by Marvel Comics. The character, who first appeared in "X-Men" #12
(July 1965), was created by writer Stan Lee and artist/co-writer Jack Kirby. He is the stepbrother of Professor X.
</item 96>

<item 97>
Atomic Playboys
Atomic Playboys is the first studio album by guitarist Steve Stevens, released in 1989 through Warner Bros. Records; a remastered edition containing two bonus
tracks was reissued on August 5, 2013 through Rock Candy Records. The album reached No. 119 on the U.S. "Billboard" 200 chart. The cover art was done by
surrealist artist H.R. Giger, who designed the Xenomorph creature in the "Alien" film series.
</item 97>

<item 98>
John Kassir
He is also known for his various roles in season 1 of The Amanda Show. He voiced the Ice King in the original Adventure Time pilot but was replaced by Tom Kenny
for the series. He also provided additional voice over work for Sonic the Hedgehog, Eek! The Cat, The Brothers Flub, Dead Rising, Casper's Scare School, Spider
- Man 3, Curious George 2: Follow That Monkey!, Diablo III, Monsters University, The Prophet, Halo 5: Guardians and The Secret Life of Pets.
</item 98>

<item 99>
Kuroi Senji
Kuroi Senji (黒井 千次) is a pen name of Osabe Shunjirō (長部 瞬二郎, born May 28, 1932), Japanese author of fiction and essays.
</item 99>

<item 100>
Zig & Sharko
The series takes place on a volcanic island and revolves around an eternal war between Zig, a brown hyena, and Sharko, a large, muscular great white shark. The
cause of the war is Marina, a beautiful mermaid with red hair; Sharko is in love with Marina, while Zig wants only to eat her. Zig spends most of his time
trying to capture and eat Marina, and is frequently seen tricking her into lying down on a giant submarine sandwich roll prepared with veggies and condiments.
He concocts more elaborate schemes reminiscent of Wile E. Coyote, but like the coyote's, these are always foiled by Sharko, bad luck, or both, and often result
in his grievous bodily injury. Zig is a native of Africa and arrived at the island as a baby in a shipwreck or plane wreck.
</item 100>
=== END ITEM id=2c2dd2004b57e66b ===

=== ITEM id=dbca887ea7d24904 ===
Gold sentences and facts:
Sentence 0: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 0.0: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA.
  Fact 0.1: Rio Linda High School has an enrollment of 2,035 students.
  Fact 0.2: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 0.3: Rio Linda High School was formerly part of the Grant Unified School District.
Sentence 1: The composition of the House is established by Article One of the United States Constitution. The House is composed of Representatives who sit in congressional districts that are allocated to each of the 50 states on a basis of population as measured by the U.S. Census, with each district entitled to one representative. Since its inception in 1789, all Representatives have been directly elected. The total number of voting representatives is fixed by law at 435. As of the 2010 Census, the largest delegation is that of California, with fifty - three representatives. Seven states have the smallest delegation possible, a single representative: Alaska, Delaware, Montana, North Dakota, South Dakota, Vermont, and Wyoming.
  Fact 1.0: The composition of the House is established by Article One of the United States Constitution.
  Fact 1.1: The House is composed of Representatives who sit in congressional districts.
  Fact 1.2: The congressional districts are allocated to each of the 50 states on a basis of population as measured by the U.S. Census.
  Fact 1.3: Each congressional district is entitled to one representative.
  Fact 1.4: Since its inception in 1789, all Representatives have been directly elected.
  Fact 1.5: The total number of voting representatives is fixed by law at 435.
  Fact 1.6: As of the 2010 Census, the largest delegation is that of California, with fifty-three representatives.
  Fact 1.7: Seven states have the smallest delegation possible, a single representative.
  Fact 1.8: The seven states with a single representative are Alaska, Delaware, Montana, North Dakota, South Dakota, Vermont, and Wyoming.
Sentence 2: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 2.0: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848.
  Fact 2.1: Sacramento was founded around an embarcadero.
  Fact 2.2: John Sutter, Sr. constructed the embarcadero a few years before 1848.
  Fact 2.3: The embarcadero is at the confluence of the American and Sacramento Rivers.
Sentence 3: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 3.0: Rumors of the discovery of gold were confirmed in March 1848.
  Fact 3.1: Samuel Brannan, a San Francisco newspaper publisher and merchant, confirmed the rumors of gold.
  Fact 3.2: Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 3.3: Brannan walked through the streets of San Francisco, holding aloft a vial of gold.
  Fact 3.4: Brannan shouted 'Gold! Gold! Gold from the American River!'

Retrieved items:
<item 1>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 1>

<item 2>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 2>

<item 3>
Montana
However, at the state level, the pattern of split ticket voting and divided government holds. Democrats currently hold one of the state's U.S. Senate seats, as
well as four of the five statewide offices (Governor, Superintendent of Public Instruction, Secretary of State and State Auditor). The lone congressional
district has been Republican since 1996 and in 2014 Steve Daines won one of the state's Senate seats for the GOP. The Legislative branch had split party control
between the house and senate most years between 2004 and 2010, when the mid-term elections returned both branches to Republican control. The state Senate is, as
of 2015, controlled by the Republicans 29 to 21, and the State House of Representatives at 59 to 41.
</item 3>

<item 4>
Gold Hill Township, Gallatin County, Illinois
Gold Hill Township is one of ten townships in Gallatin County, Illinois, USA. As of the 2010 census, its population was 1,708 and it contained 811 housing
units.
</item 4>

<item 5>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 5>

<item 6>
United States House of Representatives
The composition of the House is established by Article One of the United States Constitution. The House is composed of Representatives who sit in congressional
districts that are allocated to each of the 50 states on a basis of population as measured by the U.S. Census, with each district entitled to one
representative. Since its inception in 1789, all Representatives have been directly elected. The total number of voting representatives is fixed by law at 435.
As of the 2010 Census, the largest delegation is that of California, with fifty - three representatives. Seven states have the smallest delegation possible, a
single representative: Alaska, Delaware, Montana, North Dakota, South Dakota, Vermont, and Wyoming.
</item 6>

<item 7>
Idaho's at-large congressional district
From its admittance as a state in 1890 to 1913 Idaho was represented in the United States House of Representatives by one at-large representative. After the
1910 census Idaho was awarded a second seat starting with the 63rd Congress in 1913. However both seats continued to be elected at-large on a general ticket
until the election of 1918. Since that year the state has allocated two districts for its representatives.
</item 7>

<item 8>
United States House of Representatives
As of December 2014, the annual salary of each Representative is $174,000. The Speaker of the House and the Majority and Minority Leaders earn more: $223,500
for the Speaker and $193,400 for their party leaders (the same as Senate leaders). A cost - of - living - adjustment (COLA) increase takes effect annually
unless Congress votes to not accept it. Congress sets members' salaries; however, the Twenty - seventh Amendment to the United States Constitution prohibits a
change in salary (but not COLA) from taking effect until after the next election of the whole House. Representatives are eligible for retirement benefits after
serving for five years. Outside pay is limited to 15% of congressional pay, and certain types of income involving a fiduciary responsibility or personal
endorsement are prohibited.
</item 8>

<item 9>
San Diego
The members of the city council are each elected from single member districts within the city. The mayor and city attorney are elected directly by the voters of
the entire city. The mayor, city attorney, and council members are elected to four-year terms, with a two-term limit. Elections are held on a non-partisan basis
per California state law; nevertheless, most officeholders do identify themselves as either Democrats or Republicans. In 2007, registered Democrats outnumbered
Republicans by about 7 to 6 in the city, and Democrats currently (as of 2015[update]) hold a 5-4 majority in the city council. The current mayor, Kevin
Faulconer, is a Republican.
</item 9>

<item 10>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 10>
=== END ITEM id=dbca887ea7d24904 ===
