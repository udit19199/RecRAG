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

=== ITEM id=dc9ef4bac00aa21f ===
Gold sentences and facts:
Sentence 0: Vince Herman is a guitarist and singer and songwriter best known for being one of the founding members of Leftover Salmon. Leftover Salmon started in 1989 as somewhat of a melding of the Left Hand String Band and the Salmonheads, and became more and more popular over the sixteen years that followed. The band decided to go their separate ways in 2005, but still play together (billed as Leftover Salmon) on occasion. Since the hiatus, Herman formed a new band named Great American Taxi, who released their debut album in 2007. GAT toured extensively and garnered a following, with hijinx such as joining Peter Rowan on stage, playing a Ficus tree for Moonalice. Often when finishing the first jam of the night he tells the crowd "I feel a hell of a lot more like I do now than I did a few minutes ago". Vince toured with GAT until the Leftover Salmon tours called Vince away in 2013. Rumor has it you can find him playing in Oregon these days. Great American Taxi is an ever evolving band with the likes of Todd Snider and Tim Carbone taking the stage since Vince's departure.
  Fact 0.0: Vince Herman is a guitarist, singer, and songwriter.
  Fact 0.1: Vince Herman is best known for being one of the founding members of Leftover Salmon.
  Fact 0.2: Leftover Salmon started in 1989 as a melding of the Left Hand String Band and the Salmonheads.
  Fact 0.3: Leftover Salmon became more and more popular over the sixteen years that followed.
  Fact 0.4: Leftover Salmon decided to go their separate ways in 2005.
  Fact 0.5: Leftover Salmon still play together, billed as Leftover Salmon, on occasion.
  Fact 0.6: Since the hiatus, Herman formed a new band named Great American Taxi.
  Fact 0.7: Great American Taxi released its debut album in 2007.
  Fact 0.8: Great American Taxi toured extensively and garnered a following.
  Fact 0.9: Great American Taxi hijinks included joining Peter Rowan on stage.
  Fact 0.10: Great American Taxi hijinks included playing a Ficus tree for Moonalice.
  Fact 0.11: Herman often tells the crowd, when finishing the first jam of the night, "I feel a hell of a lot more like I do now than I did a few minutes ago."
  Fact 0.12: Vince toured with Great American Taxi until the Leftover Salmon tours called Vince away in 2013.
  Fact 0.13: Vince is rumored to be playing in Oregon these days.
  Fact 0.14: Great American Taxi is an ever-evolving band.
  Fact 0.15: Todd Snider and Tim Carbone have taken the stage with Great American Taxi since Vince's departure.
Sentence 1: Ask The Fish is a 1995 (see 1995 in music) live album by Leftover Salmon. It was originally released in 1995, but was reissued once in 1997 by Hollywood Records, and another time in 2001 on Bert Records.
  Fact 1.0: Ask The Fish is a 1995 live album by Leftover Salmon.
  Fact 1.1: Ask The Fish was originally released in 1995.
  Fact 1.2: Ask The Fish was reissued once in 1997 by Hollywood Records.
  Fact 1.3: Ask The Fish was reissued another time in 2001 on Bert Records.

Retrieved items:
<item 1>
Ask the Fish
Ask The Fish is a 1995 (see 1995 in music) live album by Leftover Salmon. It was originally released in 1995, but was reissued once in 1997 by Hollywood
Records, and another time in 2001 on Bert Records.
</item 1>

<item 2>
Fischerspooner
Fischerspooner is an electroclash duo and performance troupe formed in 1998 in New York City. The name is a combination of the founders' last names, Warren
Fischer and Casey Spooner.
</item 2>

<item 3>
Shark in the Park
Shark in the Park was a New Zealand television drama series. A police procedural, it revolved around the professional and private lives of a group of officers
at a Wellington police station under the command of Inspector Brian "Sharky" Finn. The title came from the informal code term used by officers to indicate that
the Inspector was about and they should "look busy".
</item 3>

<item 4>
We Are Acid Mothers Afrirampo!
We Are Acid Mothers Afrirampo! is an album by members of Afrirampo and Acid Mothers Temple, under the band name Acid Mothers Afrirampo.
</item 4>

<item 5>
Something Like a Bird
Something Like a Bird is an album by Charles Mingus, released on the Atlantic label in 1981. The album reached a peak position of number 37 on the "Billboard"
Jazz Albums chart. Mingus is featured as composer and director but does not actually play on this album as his ALS had progressed to the point where he was no
longer able to do so. These were the last sessions of his own music he ever participated in, although he did attend one session for the partial collaboration
with Joni Mitchell, Mingus before his death in January 1979.
</item 5>

<item 6>
The SpongeBob Movie: Sponge Out of Water
Tom Kenny as the voice of SpongeBob SquarePants / The Invincibubble and Gary the Snail Clancy Brown as the voice of Mr. Krabs / Sir Pinch - a-Lot, SpongeBob and
Squidward's boss Rodger Bumpass as the voice of Squidward Tentacles / Sour Note, SpongeBob's coworker Bill Fagerbakke as the voice of Patrick Star / Mr.
Superawesomeness, SpongeBob's neighbor and best friend Mr. Lawrence as the voice of Plankton / Plank - Ton, Mr. Krabs' arch - rival and Karen's husband Jill
Talley as the voice of Karen, Plankton's sentient computer sidekick and wife Carolyn Lawrence as the voice of Sandy Cheeks / The Rodent, a squirrel from Texas
Mary Jo Catlett as the voice of Mrs. Puff, SpongeBob's boating school teacher Lori Alan as the voice of Pearl Krabs, a teenage whale who is Mr.
</item 6>

<item 7>
Our Prayer
"Our Prayer" is a wordless hymn composed by Brian Wilson for American rock band the Beach Boys. It was intended for the "Smile" album until the project was
shelved. It was then released on their 1969 album "20/20" with additional production by the Beach Boys without involvement from Wilson. As a solo artist, Wilson
rerecorded and released the piece on his 2004 version of "Smile" in medley with the 1953 doo-wop standard "Gee".
</item 7>

<item 8>
Poor Unfortunate Souls
``Poor Unfortunate Souls ''is a song from the Walt Disney Pictures animated film The Little Mermaid. Written by Howard Ashman and Alan Menken and performed by
Pat Carroll,`` Poor Unfortunate Souls'' is sung to Princess Ariel by Ursula the Sea Witch. In a style that combines Broadway theatre with Burlesque, Ursula uses
the song to seduce Ariel into trading her voice for the chance to temporarily become human.
</item 8>

<item 9>
Anna (Go to Him)
John Lennon -- vocals, acoustic rhythm guitar Paul McCartney -- bass, backing vocals George Harrison -- lead guitar, backing vocals Ringo Starr -- drums
</item 9>

<item 10>
Lori Alan
Lori Alan (born July 18, 1966) is an American actress, comedian, and voice actress. She has played a long - running role as Pearl Krabs on the animated
television series SpongeBob SquarePants. She also voiced Diane Simmons on Family Guy, the Invisible Woman on The Fantastic Four, and The Boss in the Metal Gear
video game series. Alan is active with animal rescue and politics, and she currently lives in Los Angeles.
</item 10>

<item 11>
Don't Stop Believin'
A reprise of the Pilot version is featured in the 2015 episode`` 2009''.
</item 11>

<item 12>
John Kassir
He is also known for his various roles in season 1 of The Amanda Show. He voiced the Ice King in the original Adventure Time pilot but was replaced by Tom Kenny
for the series. He also provided additional voice over work for Sonic the Hedgehog, Eek! The Cat, The Brothers Flub, Dead Rising, Casper's Scare School, Spider
- Man 3, Curious George 2: Follow That Monkey!, Diablo III, Monsters University, The Prophet, Halo 5: Guardians and The Secret Life of Pets.
</item 12>

<item 13>
She's a Rainbow
London Genre Psychedelic pop baroque pop psychedelic rock Length 2: 48 (US promo single edit) 4: 10 (US single) 4: 35 (album version) Label London (US) Decca
(UK) Songwriter (s) Jagger / Richards Producer (s) The Rolling Stones The Rolling Stones US singles chronology ``In Another Land ''(1967)`` She's a Rainbow''
(1967) ``Jumpin 'Jack Flash ''(1968) Their Satanic Majesties Request track listing 10 tracks Side one`` Sing This All Together'' ``Citadel ''`` In Another
Land'' ``2000 Man ''`` Sing This All Together (See What Happens)'' Side two ``She's a Rainbow ''`` The Lantern'' ``Gomper ''`` 2000 Light Years from Home'' ``On
with the Show ''
</item 13>

<item 14>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Matt Berry as the voice of Bubbles, a time - traveling dolphin Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as
the voice of Perch Perkins and other fish characters Nolan North as the voice of Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as
the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 14>

<item 15>
Evolution of fish
The evolution of fish began about 530 million years ago during the Cambrian explosion. It was during this time that the early chordates developed the skull and
the vertebral column, leading to the first craniates and vertebrates. The first fish lineages belong to the Agnatha, or jawless fish. Early examples include
Haikouichthys. During the late Cambrian, eel - like jawless fish called the conodonts, and small mostly armoured fish known as ostracoderms, first appeared.
Most jawless fish are now extinct; but the extant lampreys may approximate ancient pre-jawed fish. Lampreys belong to the Cyclostomata, which includes the
extant hagfish, and this group may have split early on from other agnathans.
</item 15>

<item 16>
Immanu El
Immanu El started as a musical experiment in 2004 by 16-year-old Claes Strängberg, who was soon joined by his twin brother Per and friends David Lillberg,
Jonatan Josefsson. After a few concerts in Sweden, supporting such bands as Logh and Loney, Dear, Immanu El was booked to perform at Rookiefestivalen in
Hultsfred, a festival hosted by Hultsfredsfestivalen (Rockparty) - the biggest Swedish music festival at the time and an opportunity for unsigned bands to
perform at a major event. The band released their first demo EP titled "Killerwhale" in 2005, before they signed with Swedish independent record label And the
Sound Records and Japanese label Thomason Sounds (Inpartmaint) in 2006.
</item 16>

<item 17>
Secret of the Wings
Jeff Bennett as Clank, a large tinker fairy. Jane Horrocks as Fairy Mary, the oversee of all tinker fairies. Jodi Benson as Healing Fairy. Kari Wahlgren as
Receptionist. Thomas Lennon as Reading Fairy. Ben Diskin as Slush, a Glacier Fairy. Jesse McCartney as Terence, a dust fairy. Jeff Bennett as Fairy Gary, the
oversee of all dust fairy. Kathy Najimy as The Minister of Summer. John DiMaggio as The Minister of Autumn. Steve Valentine as The Minister of Spring. Dee
Bradley Baker as Cheese / Fiona / Blaze. Anjelica Huston as Queen Clarion, the queen of all Pixie Hollow and Lord Milori's love interest.
</item 17>

<item 18>
Sons of the Never Wrong
The Sons of the Never Wrong is a Chicago-based singer/songwriter folk music trio founded in 1992. Current band members are Bruce Roper, Deborah Lader (since
1998), and Sue Demel.
</item 18>

<item 19>
Firebirds (album)
Firebirds is a 1968 album by two American jazz musicians, Prince Lasha (alto saxophone, flute, alto clarinet) and Sonny Simmons (alto saxophone, English horn).
Other participating musicians in this album were bassist Buster Williams, drummer Charles Moffett and vibraphonist Bobby Hutcherson.
</item 19>

<item 20>
Madina Lake
Madina Lake is an American alternative rock band formed in Chicago in 2005. Madina Lake released their debut album "From Them, Through Us, to You" through
Roadrunner Records on March 27, 2007. Madina Lake won Best International Newcomer at the Kerrang! Awards 2007. The group disbanded in September 2013 before
reuniting in February 2017.
</item 20>

<item 21>
Holding Out for a Hero
Japanese singer Miki Asakura recorded the song in Japanese as ヒーロー HOLDING OUT FOR A HERO in 1984. Elizabeth Daily recorded the song as the series theme song to
the TV series Cover Up. Jennifer Saunders recorded the song for the 2004 film Shrek 2. It was also featured on the associated soundtrack. Frou Frou also
recorded an alternatively tuned version of the song for Shrek 2 which appears during the film credits and in the soundtrack. American Post-Hardcore band Emery
also did a cover for the 2005 Fearless Records compilation Punk Goes 80's. Ella Mae Bowen recorded a country version of the song which appeared on the
soundtrack to the 2011 remake of Footloose.
</item 21>

<item 22>
Big Mouth (TV series)
Nick Kroll as: Nick Birch, an adolescent boy, with a mother named Diane who babies him and father named Elliot who overshares. He also has an older brother
named Judd and a sister named Leah. Maurice the Hormone Monster, a wild thing - type monster who follows Andrew around and is responsible for his brooding
sexual desires, which frequently occur at inappropriate moments. Coach Steve, the middle school gym class teacher, who is incompetent and overly talkative,
often trying to get his colleagues -- or even the students -- to hang out (often to no avail). It is heavily implied that the coach may be mentally disabled.
Kroll also voices Lola, Lady Liberty, a ladybug, Joe Walsh, the ghosts of Picasso and Richard Burton, and Sylvester Stallone.
</item 22>

<item 23>
Brunswick Boat Group
The Brunswick Boat Group, headquartered in Knoxville, Tennessee, United States, is the largest maker of pleasure boats in the world. The company's net sales
were US$1.7 billion in 2008, and US$1.0 billion in 2012. The Boat Group makes Sea Ray, Bayliner and Meridian pleasure boats; Boston Whaler offshore fishing
boats; and Crestliner, Cypress Cay, Harris (formerly FloteBote), Lowe, Lund, Princecraft fishing, deck and pontoon boats. Brunswick is one of the largest boat
makers by units in Europe, with Quicksilver, Uttern and Valiant boat brands. In New Zealand, Brunswick also owns the Rayglass boat brand. Brunswick markets its
specialty boats through Brunswick Commercial and Government Products. Attwood and Kellogg boat parts and accessories, once a part of the group, are now a part
of the Mercury Marine group.
</item 23>

<item 24>
Fisher Brothers
Fisher Brothers is a real estate firm in New York City. It was formed by Martin Fisher in 1915, soon joined by his brothers Larry (born 1907), and Zachary (born
1910). The Fisher family has substantial real estate holdings in New York City and elsewhere and are considered one of the "royal families" of New York real
estate, alongside such clans as the Dursts, Roses, Rudins, and Tishmans. The family's fortune was estimated at $800 million in 1988.
</item 24>

<item 25>
Zig & Sharko
The series takes place on a volcanic island and revolves around an eternal war between Zig, a brown hyena, and Sharko, a large, muscular great white shark. The
cause of the war is Marina, a beautiful mermaid with red hair; Sharko is in love with Marina, while Zig wants only to eat her. Zig spends most of his time
trying to capture and eat Marina, and is frequently seen tricking her into lying down on a giant submarine sandwich roll prepared with veggies and condiments.
He concocts more elaborate schemes reminiscent of Wile E. Coyote, but like the coyote's, these are always foiled by Sharko, bad luck, or both, and often result
in his grievous bodily injury. Zig is a native of Africa and arrived at the island as a baby in a shipwreck or plane wreck.
</item 25>

<item 26>
Gossip Candy
Gossip Candy is an extended play by Japanese recording artist and songwriter Kumi Koda. It was released on July 7, 2010, by Koda's record label, Rhythm Zone.
Koda's fifth extended play, "Gossip Candy" consists of five recordings; "Lollipop, Inside Fishbowl, Outside Fishbowl, For You," and a cover of "Got to Be Real",
originally performed by Cheryl Lynn. It was released in three different formats: Digital EP, CD and CD+DVD. The CD only version was re-released as the "Dream
Music Park" edition with a bonus baseball cap. The "Dream Music Park" concert was later released on the CD+2DVD edition of "Dejavu.
</item 26>

<item 27>
The Suite Life on Deck
The show's theme song, ``Livin 'the Suite Life, ''was written by John Adair and Steve Hampton (who also wrote the themes for fellow Disney Channel series The
Suite Life of Zack & Cody, Phil of the Future, and Wizards of Waverly Place, as well as the theme for the ABC Kids series Power Rangers: RPM), with music
composed by Gary Scott (who also composed the music cues to signal scene changes and promo breaks, some of which are styled similarly to the theme), and is
performed by British singer Steve Rushton (who is only credited for performing the theme in the second season).
</item 27>

<item 28>
List of Family Guy cast members
Mila Kunis voices Meg Griffin. Kunis won the role after auditions and a slight rewrite of the character, in part due to her performance on That '70s Show.
MacFarlane called Kunis back after her first audition, instructing her to speak slower, and then told her to come back another time and enunciate more. Once she
claimed that she had it under control, MacFarlane hired her. Kunis described her character as ``the scapegoat ''. She further explained,`` Meg gets picked on a
lot. But it's funny. It's like the middle child. She is constantly in the state of being an awkward 14 - year - old, when you're kind of going through puberty
and what - not. She's just in a perpetual mode of humiliation. And it's fun.''
</item 28>

<item 29>
Queen (band)
In September 2010, Brian May announced in a BBC interview that Sacha Baron Cohen was to play Mercury in a film of the same name. Time commented with approval on
his singing ability and visual similarity to Mercury. However, in July 2013, Baron Cohen dropped out of the role due to "creative differences" between him and
the surviving band members. In December 2013, it was announced that Ben Whishaw, best known for playing Q in the James Bond film Skyfall, had been chosen to
replace Cohen in the role of Mercury. The motion picture is being written by Peter Morgan, who had been nominated for Oscars for his screenplays The Queen and
Frost/Nixon. The film, which is being co-produced by Robert De Niro's TriBeCa Productions, will focus on Queen's formative years and the period leading up to
the celebrated performance at the 1985 Live Aid concert.
</item 29>

<item 30>
Light Sings
"Light Sings" is a song written by Will Holt and Gary William Friedman and performed by The 5th Dimension. It reached #12 on the U.S. adult contemporary chart,
#15 on the Canadian adult contemporary chart, #22 on the Canadian pop chart, and #44 on the "Billboard" Hot 100 in 1971. It was featured on their 1971 album,
"Love's Lines, Angles and Rhymes".
</item 30>

<item 31>
List of Family Guy cast members
The recurring guest voices include Adam Carolla as Death, Patrick Stewart as Susie Swanson, Scott Grimes as Kevin Swanson and Sanaa Lathan as Donna Tubbs Brown.
Previous recurring guests included Phyllis Diller in three episodes as Peter's Mother, Thelma, and Charles Durning as Peter's father, Francis. Both characters
have since died, but Durning returned once to play Francis as a ghost. Early in the show's run, Fred Willard and Jane Lynch had a recurring role as a family of
nudists. James Woods as James Woods.
</item 31>

<item 32>
Lori Alan
Lori Alan is an American actress, comedian, and voice actress. She has played a long - running role as Pearl Krabs on the animated television series SpongeBob
SquarePants. She also voiced Diane Simmons on Family Guy, the Invisible Woman on The Fantastic Four, and The Boss in the Metal Gear video game series. Alan is
active with animal rescue and politics, and she currently lives in Los Angeles.
</item 32>

<item 33>
Vince Herman
Vince Herman is a guitarist and singer and songwriter best known for being one of the founding members of Leftover Salmon. Leftover Salmon started in 1989 as
somewhat of a melding of the Left Hand String Band and the Salmonheads, and became more and more popular over the sixteen years that followed. The band decided
to go their separate ways in 2005, but still play together (billed as Leftover Salmon) on occasion. Since the hiatus, Herman formed a new band named Great
American Taxi, who released their debut album in 2007. GAT toured extensively and garnered a following, with hijinx such as joining Peter Rowan on stage,
playing a Ficus tree for Moonalice. Often when finishing the first jam of the night he tells the crowd "I feel a hell of a lot more like I do now than I did a
few minutes ago". Vince toured with GAT until the Leftover Salmon tours called Vince away in 2013. Rumor has it you can find him playing in Oregon these days.
Great American Taxi is an ever evolving band with the likes of Todd Snider and Tim Carbone taking the stage since Vince's departure.
</item 33>

<item 34>
Koerner, Ray & Glover
Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota: "Spider" John Koerner on guitar and vocals, Dave "Snaker" Ray
on guitar and vocals, and Tony "Little Sun" Glover on harmonica. They were notable figures of the revival of folk music and blues in the 1960s.
</item 34>

<item 35>
Silly Sally
"Silly Sally" is a song by Iron Butterfly that was released as a single in 1971 after the departure of Doug Ingle. Mike Pinera and M. Jones wrote "Silly Sally"
in an attempt to keep the band together. Though the usual B-side is "Stone Believer", it has also been issued with "Butterfly Bleu" (voice box solo) on the
B-side. The single did not chart and in 1971 Iron Butterfly disbanded.
</item 35>

<item 36>
List of SpongeBob SquarePants cast members
Actor Character (s) Tom Kenny SpongeBob SquarePants Gary the Snail French Narrator Hans Patchy the Pirate Harold SquarePants Dirty Bubble Grandpa SquarePants
Other miscellaneous characters Clancy Brown Mr. Krabs Other miscellaneous characters Rodger Bumpass Squidward Tentacles Other miscellaneous characters Bill
Fagerbakke Patrick Star Other miscellaneous characters Mr. Lawrence Plankton Potty the Parrot Realistic Fish Head Larry the Lobster Other miscellaneous
characters Jill Talley Karen Other miscellaneous characters Carolyn Lawrence Sandy Cheeks Other miscellaneous characters Mary Jo Catlett Mrs. Puff Other
miscellaneous characters Lori Alan Pearl Other miscellaneous characters
</item 36>

<item 37>
Living Loud
Living Loud was a recording project featuring bass player and songwriter Bob Daisley, Uriah Heep drummer Lee Kerslake, guitarist Steve Morse of Deep Purple and
Cold Chisel singer Jimmy Barnes. Deep Purple keyboards player Don Airey made a guest appearance.
</item 37>

<item 38>
Reese and the Smooth Ones
Reese and the Smooth Ones is a 1969 album by the Art Ensemble of Chicago recorded in Paris for the French BYG Actuel label. It features performances by Lester
Bowie, Joseph Jarman, Roscoe Mitchell and Malachi Favors Maghostut.
</item 38>

<item 39>
Live at the Lighthouse (Elvin Jones album)
Live at the Lighthouse is a live album by jazz drummer Elvin Jones featuring performances recorded in 1972 at the Lighthouse Café in California, and released on
the Blue Note label. The album was originally released as a double LP and subsequently released on two CDs with additional material.
</item 39>

<item 40>
Wilson Phillips
Wilson Phillips is an American vocal group consisting of Carnie Wilson, Wendy Wilson, and Chynna Phillips, the daughters, respectively, of Brian Wilson of The
Beach Boys and of John and Michelle Phillips of The Mamas & the Papas.
</item 40>

<item 41>
Beyond Warped Live Music Series
Beyond Warped Live Music Series is a Dualdisc DVD/CD by the Huntington Beach, California punk rock band Guttermouth, released in 2005 by Immergent Records. The
DVD side of the disc contains a 9-song live performance by the band on the 2004 Warped Tour, filmed in high definition and mixed in 5.1 Dolby surround sound. It
also contains audio tracks of the studio album versions of each song from the setlist. The CD side of the disc contains the studio album versions of all 9 songs
from the setlist. Some of the songs are mistitled on the album sleeve and DVD menus.
</item 41>

<item 42>
Grease (film)
In the summer of 1958, greaser Danny Zuko and sweet Australian girl Sandy Olsson meet at the beach and fall in love. When the summer comes to an end, Sandy,
whose family is returning to Australia, worries that they might never meet again, but Danny tells her that their love is ``only the beginning. ''At the
beginning of the new school year at Rydell High School (`` Grease''), Danny reunites with his fellow gang members, the T - Birds, of whom his best friend
Kenickie, along with Doody, Sonny, and Putzie are members. Meanwhile, unbeknownst to Danny, Sandy arrives at school, with her family's plans having changed,
with her new friend Frenchy, a member of the Pink Ladies. Other Pink Ladies Rizzo, Marty, and Jan also arrive, excited to be seniors, as does Patty Simcox, a
high - achieving cheerleader.
</item 42>

<item 43>
These Are the Vistas
These Are the Vistas was the second studio album released by the jazz trio The Bad Plus, and the band's first album for a major label (Columbia Records). The
album was the listening public's first widespread opportunity to hear the band, which Jim Fusilli of the "Wall Street Journal" called a "jazz power trio with a
rock-and-roll heart." The album features several cover songs: Nirvanas "Smells Like Teen Spirit," Blondies "Heart of Glass," and Aphex Twins "Flim". In November
2009, NPR's "All Songs Considered" selected the album as one of the 50 "most important" recordings of the decade.
</item 43>

<item 44>
The SpongeBob Movie: Sponge Out of Water
The SpongeBob Movie: Sponge Out of Water is a 2015 American 3D live-action/animated absurdist comedy film based on the animated television series "SpongeBob
SquarePants". A stand-alone sequel to "The SpongeBob SquarePants Movie" (2004), it was directed by former series showrunner Paul Tibbitt in his directorial
debut, with live-action sequences directed by Mike Mitchell. It was the first film to be produced by Paramount Animation and the second film in the "SpongeBob
SquarePants" film series. The film stars Antonio Banderas and features the show's regular voice cast, who returned to reprise their respective roles from the
series and the previous film. The plot follows a pirate named Burger Beard, who steals the Krabby Patty secret formula using a magical book that makes any text
written upon it come true. SpongeBob and his friends must travel to the surface to confront Burger Beard and get the formula back.
</item 44>

<item 45>
Portugal
There are more than 100 freshwater fish species, varying from the giant European catfish (in the Tagus International Natural Park) to some small and endemic
species that live only in small lakes (along the western portion of country, for example). Some of these rare and specific species are highly endangered because
of habitat loss, pollution and drought. Up-welling along the west coast of Portugal makes the sea extremely rich in nutrients and diverse species of marine
fish; the Portuguese marine waters are one of the richest in the world. Marine fish species are more common, and include thousands of species, such as the
sardine (Sardina pilchardus), tuna and Atlantic mackerel. Bioluminescent species are also well represented (including species in different colour spectrum and
forms), like the glowing plankton that are possible to observe in some beaches.
</item 45>

<item 46>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Antonio Banderas as Burger Beard, the pirate who stole the Krabby Patty formula Matt Berry as the voice of Bubbles, a time - traveling dolphin
Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as the voice of Perch Perkins and other fish characters Nolan North as the voice of
Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 46>

<item 47>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 47>

<item 48>
John Mayer
Around this time Mayer announced that he was "closing up shop on acoustic sensitivity".  In the spring of 2005, Mayer formed the John Mayer Trio with bassist
Pino Palladino and drummer Steve Jordan, both of whom he had met through studio sessions. The trio combined blues and rock music. In October 2005 they opened
for the Rolling Stones and that November released a live album called Try! The band took a break in mid-2006.
</item 48>

<item 49>
Filet-O-Fish
As of December 2014, the US Filet - O - Fish contains a battered, fried fish fillet made from Alaska pollock. In the Republic of Ireland either hoki or Alaska
pollock may be served. In New Zealand and the United Kingdom Filet - O - Fish contains hoki instead of Alaska pollock. McDonald's Canada, United States, United
Kingdom, Australia, New Zealand, Portugal, Czech Republic, The Netherlands and Hong Kong use a half slice of cheese in each Filet - O - Fish sandwich.
</item 49>

<item 50>
Massaccesi
Massaccesi is John Fanning (born 1978) of Hampton, New Hampshire, United States. He is a multimedia artist, utilizing performance, installation, physical art
pieces, experimental sound compositions electronic music, video & more, generally using the themes of recycling/re-usage and unique concepts (the sound of trash
in refugee camps, building a city out of a city's recycling, performances based on the southern Asian sport of Buzkashi, sleeping, worshiping trash). having
released for such record labels as Phthalo. He was previously known as DJ Entox, and he used to edit a hardcore techno/gabber music fanzine called "The Skreem".
He took his artist alias from the Italian horror film director Joe d'Amato whose real name was Aristide Massaccesi. Massaccesi has had exhibitions of work &
performed numerous times around the world.
</item 50>

<item 51>
Plankton
Plankton (singular plankter) are the diverse collection of organisms that live in the water column of large bodies of water and are unable to swim against a
current. They provide a crucial source of food to many large aquatic organisms, such as fish and whales.
</item 51>

<item 52>
Filet-O-Fish
As of December 2014, the Filet - O - Fish contains a battered, fried fish fillet made from Alaska pollock. In the Republic of Ireland either hoki or Alaska
pollock may be served. In New Zealand and the United Kingdom Filet - O - Fish contains hoki instead of Alaska pollock. McDonald's Canada, United States, United
Kingdom, Australia, New Zealand, Portugal, Czech Republic, The Netherlands and Hong Kong use a half slice of cheese in each Filet - O - Fish sandwich.
</item 52>

<item 53>
Four Strong Winds
Neil Young recorded the song for his 1978 album Comes a Time, with harmony vocals from Nicolette Larson, and on The Band's The Last Waltz. It has received
significant airplay over album oriented rock and classic rock radio stations and has become part of Young's concert repertoire, including featured performances
during Young's yearly appearances at Farm Aid benefit concerts.
</item 53>

<item 54>
Queen (band)
On 20 September 2013, Queen + Adam Lambert performed at the iHeartRadio Music Festival at the MGM Grand Hotel & Casino in Las Vegas. On 6 March 2014, the band
announced on Good Morning America that Queen + Adam Lambert will tour North America in Summer 2014. The band will also tour Australia and New Zealand in
August/September 2014. In an interview with Rolling Stone, May and Taylor said that although the tour with Lambert is a limited thing, they are open to him
becoming an official member, and cutting new material with him.
</item 54>

<item 55>
Rio (song)
Director Russell Mulcahy filmed the vivid music video for ``Rio '', which featured iconic images of the band in Antony Price suits, singing and playing around
on a yacht speeding over the crystal blue Caribbean Sea. Short segments show band members trying to live out their assorted daydreams, only to be teased,
tormented, and made fools of by a body - painted vixen Reema Ruspoli.
</item 55>

<item 56>
Hans Mathisen
Hans Mathisen (born 27 July 1967 in Sandefjord, Norway) is a Norwegian Jazz guitarist, educated on the Jazzprogram at Trondheim musikkonservatorium (1988–90),
well known for his Pat Metheny and Wes Montgomery inspired performances. He is the brother of Jazz musicians Per Mathisen (bass), Nils Mathisen (keyboards,
guitar and violon) and Ole Mathisen (saxophone and clarinet).
</item 56>

<item 57>
Five Fingers Group
The Five Fingers Group (also known as "The Five Fingers") is a group of summits on the divide between Pitt Lake and Coquitlam Lake and north of Widgeon Lake, in
British Columbia, Canada. The nearest populated areas are Anmore and Coquitlam. The peaks, all part of the same massif, are named for the fingers of a hand, but
none of the names are official
</item 57>

<item 58>
When I'm Sixty-Four
Paul McCartney -- lead and backing vocals, bass guitar, piano John Lennon -- backing vocals, lead guitar George Harrison -- backing vocals, guitar Ringo Starr
-- drums, tubular bells Robert Burns, Henry MacKenzie, Frank Reidy -- two clarinets, bass clarinet
</item 58>

<item 59>
It's Garry Shandling's Show
The series' theme song was ``This is the Theme to Garry's Show '', sung by Los Angeles musician Bill Lynch. The song's lyrics are self - referential, explaining
how the song came to be (`` Garry called me up and asked if I would write his theme song'') and asking what the listener thinks of it.
</item 59>

<item 60>
Bowling for Soup
Burney and Chandler soon formed the Folkadots, while Wiseman formed Gary & the Wiseman. Burney and Chandler, along with Morrill, also formed the band Slaw.
Around this time, Reddick formed the band Terminal Seasons. Not too long after, Jaret Reddick and Lance Morrill formed coolfork!, which Chris Burney later
joined. The band was in full swing by 1993, playing such venues as the Refuge. A few months later, after forming a band called Rubberneck, the group took the
name Bowling for Soup (inspired by Bowling for Dollars) in 1994, and the band was officially formed in Wichita Falls on June 4, 1994 by Jaret Reddick (lead
vocals, guitar), Chris Burney (guitar, backing vocals), Erik Chandler (bass, backing vocals, acoustic guitar), and Lance Morrill (drums, percussion, backing
vocals). Morrill left the band in 1998 (on good terms) and was replaced by friend Gary Wiseman of Gary and the Wisemen. The band's name was derived from a
comedy act by Steve Martin.
</item 60>

<item 61>
Stephen Trombley
Stephen Trombley (Born Star Lake, New York, 8 December 1954) is an American author, filmmaker and musician. He took British citizenship in 2003 and is a dual
national. He is president of the independent film and television production company Worldview Pictures.
</item 61>

<item 62>
Defunkt
Defunkt is a musical group founded by trombonist/singer Joseph Bowie 1978 in New York City, United States, and still active. Their music touches on elements of
punk rock, funk and jazz.
</item 62>

<item 63>
Don't Ask Me Why (Billy Joel song)
"Don't Ask Me Why" is a Billy Joel song released in 1980. The track contains all acoustic and Latin percussion instruments performing in an Afro-Cuban rhythmic
style. An eclectic, instrumental "Latin Ballroom" piano solo, played over the bridge section after the second verse, is also featured in part of the song; Joel
states that the mix for the midsection includes "fifteen pianos overdubbed on top of each other." The song spent two weeks at number one on the Adult
Contemporary chart and peaked at number nineteen on the "Billboard" Hot 100.
</item 63>

<item 64>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 64>

<item 65>
African Guitar Summit
The nine musicians rehearsed and arranged for three days, sharing stories and experiences. On the fourth day the group debuted in a concert at CBC's Glenn Gould
Studio. The following three days were spent in CBC Studio 211 recording their self-titled CD. Everything was recorded live off the floor, in one or two takes.
</item 65>

<item 66>
Dragonfly (Masami Okui album)
Dragonfly is the tenth album by Masami Okui, released on 2 February 2005. This album is the first album she released under her own record label company
"Evolution".
</item 66>

<item 67>
Pitch Perfect 3
The Bellas are left in disgrace after the incident with no hopes of winning the competition until Stacie calls the girls to inform she has given birth to a baby
girl and named her Bella. This motivates the Bellas to just perform their hearts out without trying to win. Back at the USO competition, the Bellas perform
tremendously to adoring crowds through different performances, repairing their reputation and chances to win in the process. Fergus is accepted by Amy, who
believes he came to one of their performances to see her. He accidentally reveals that he has not seen her perform at all, while confessing that he is only
trying to acquire an offshore account Amy's mother set up which contains US $180 million. After Amy shuts out Fergus again, Chicago and Zeke escort her away
from her father, who swears revenge on her. Meanwhile, only Beca is asked personally by DJ Khaled to open for him, disregarding the other Bellas. Beca politely
declines the offer and leaves to her room. Later, the Bellas are taken away by a Frenchman in a dark grey van out onto a yacht in a nearby harbor.
</item 67>

<item 68>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 68>

<item 69>
Pitch Perfect 3
The yacht belongs to Fergus, who is using the Bellas as a means to get Amy to come for him. Amy and Beca hear of the kidnapping and decide to rescue the Bellas.
Beca distracts Fergus by having the Bellas perform ``Toxic ''for him and two of his men, just as Amy sets the yacht to explode. The Bellas escape the yacht just
before it blows. Fergus survives the explosion and is arrested for his crimes.
</item 69>

<item 70>
Bob Franceschini
Bob Franceschini (born 1961) is an American jazz saxophonist, songwriter, and arranger. He also plays clarinet and ethnic flutes. He has appeared on more than
eighty albums of other recording artists, including those of Mike Stern, Paul Simon, and Willie Colón. He, Bob Reynolds and Bob Hemenger have hosted two
saxophone retreats in Nashville called the Inside Outside Saxophone Retreat.
</item 70>

<item 71>
Queen (band)
Their performance at 1985's Live Aid is ranked among the greatest in rock history by various music publications, with a 2005 industry poll ranking it the best.
In 1991, Mercury died of bronchopneumonia, a complication of AIDS, and Deacon retired in 1997. Since then, May and Taylor have occasionally performed together,
including with Paul Rodgers (2004–09) and with Adam Lambert (since 2011). In November 2014, Queen released a new album, Queen Forever, featuring vocals from the
late Mercury.
</item 71>

<item 72>
Hellos and Goodbyes
Hellos & Goodbyes by Buck-O-Nine was released in 2000 on Offramp Records, and consists of fifteen tracks recorded at a live performance in Japan in 1999, plus
five previously unreleased studio tracks. This album features drummer Jeff Hawthorne, who became the band's permanent drummer in 1998, and bassist John Bell,
who joined the band just a few weeks prior to their tour of Japan. In fact, Bell's first live performances with the band were on this tour. The studio tracks
were recorded later in 1999, at the same studio where "Libido" was recorded. Offramp Records was a label started by singer Jon Pebsworth and his wife Laura. The
label also released an album by The Scrimmage Heroes, band Buck-O-Nine toured with on its last U.S. tour. The tour ended prematurely when John Bell became ill
and required emergency surgery.
</item 72>

<item 73>
List of Miami Dolphins broadcasters
9 WBGG Jimmy Cefalo or Dick Stockton (week 4) Jim Mandich and Joe Rose 2011 -- 2015 AM 940 WINZ / FM 105.9 WBGG Jimmy Cefalo Bob Griese and Joe Rose Kim
Bokamper and Keith Sims 2016 - Present AM 560 WQAM / FM KISS 99.9 WKIS Jimmy Cefalo Jason Taylor (Preseason) Bob Griese (Regular season) and Joe Rose Kim
Bokamper and Keith Sims
</item 73>

<item 74>
Staithes group
The group contained renowned artists such as Laura Knight (who kept a studio in the village with her husband and fellow painter Harold Knight), Frederick W.
Jackson, Edward E. Anderson, Joseph R. Bagshawe, Thomas Barrett and James W. Booth.
</item 74>

<item 75>
Sky Saxon
In 2008, Saxon and the Seeds collaborated on some new songs and recordings with Billy Corgan of the Smashing Pumpkins. Saxon later appeared in the music video
of the Smashing Pumpkins' song "Superchrist". Sky Saxon's last performance and recording was done in Austin, Texas.
</item 75>

<item 76>
The Philadelphia Brass
The Philadelphia Brass is a touring professional brass quintet based in Philadelphia, Pennsylvania. Noted and acclaimed for its members' excellent musicianship
and humorous dispositions, The Philadelphia Brass has performed in over 500 concerts, toured internationally as well as throughout the United States of America,
and given numerous clinics and master classes. In addition to its status as a performing ensemble, The Philadelphia Brass is committed to public education; the
group has coached musicians of all ages, and each member is a noted music educator.
</item 76>

<item 77>
Spirit If...
Spirit If... is the debut solo album by Broken Social Scene co-founder Kevin Drew. It was released on September 18, 2007. The album is the first in a series
entitled "Broken Social Scene Presents:", with each album in the series being a particular member's solo efforts, assisted by fellow Broken Social Scene
members. Brendan Canning's album "Something for All of Us", the second in the series, was released in 2008.
</item 77>

<item 78>
Shut Up and Dance (Walk the Moon song)
The music video, a 1980s club - themed movie - style music video, was released on YouTube on October 23, 2014. It stars professional dancer Lauren Taft
alongside Petricca.
</item 78>

<item 79>
Bill Fagerbakke
William Mark Fagerbakke (/ ˈfeɪɡərbɑːki /; born October 4, 1957) is an American actor and voice actor. He is best known for his long - running roles as Patrick
Star in the animated series SpongeBob SquarePants and Michael ``Dauber ''Dybinski on the sitcom Coach. He also appeared in 12 episodes of the sitcom How I Met
Your Mother as Marshall Eriksen's father Marvin.
</item 79>

<item 80>
List of Miami Dolphins broadcasters
Years Flagship station Play - by - play Color commentator Sideline reporter 1966 AM 610 WIOD Mel Allen Dan Bossler 1967 - 69 AM 610 WIOD Bob Gallagher Henry
Barrow 1970 AM 610 WIOD Joe Croghan Larry King Henry Barrow 1971 AM 610 WIOD Rick Weaver Larry King Henry Barrow 1972 AM 610 WIOD Rick Weaver Lou Creekmur Henry
Barrow 1973 AM 610 WIOD Rick Weaver Fred Woodson Henry Barrow 1974 - 76 AM 610 WIOD Rick Weaver Allan Minter 1977 - 91 AM 610 WIOD Rick Weaver Hank Goldberg
Henry Barrow 1992 - 93 AM 610 WIOD Rick Weaver Jim Mandich 1994 - 01 AM 610 WIOD Bill Zimpfer Jim Mandich 2002 - 04 AM 560 WQAM Howard David Jim Mandich 2005 -
06 AM 790 WAXY Jimmy Cefalo Joe Rose Nat Moore 2007 - 2009 AM 560 WQAM Jimmy Cefalo Jim Mandich and Joe Rose AM 940 WINZ / FM 105.
</item 80>

<item 81>
The Stars Look Very Different Today
The Stars Look Very Different Today is the 11th album by bassist Ben Allison. It was released on Allison's own Sonic Camera label on December 3, 2013.
</item 81>

<item 82>
Stayin' Alive
The music video for the song is of a completely different concept from Saturday Night Fever. It depicts the group singing the song on an abandoned subway
terminal set at MGM Studios, directly adjacent to the one where Sgt. Pepper's Lonely Hearts Club Band was being filmed at the same time. This set featured
buildings and a train station, among others.
</item 82>

<item 83>
Feist (singer)
Leslie Feist (born 13 February 1976), known professionally as Feist, is a Canadian indie pop singer - songwriter and guitarist, performing both as a solo artist
and as a member of the indie rock group Broken Social Scene.
</item 83>

<item 84>
The SpongeBob Movie: Sponge Out of Water
Tom Kenny as the voice of SpongeBob SquarePants / The Invincibubble and Gary the Snail Antonio Banderas as Burger Beard the Pirate Clancy Brown as the voice of
Mr. Krabs / Sir Pinch - a-Lot, SpongeBob and Squidward's boss Rodger Bumpass as the voice of Squidward Tentacles / Sour Note, SpongeBob's coworker Bill
Fagerbakke as the voice of Patrick Star / Mr. Superawesomeness, SpongeBob's neighbor and best friend Mr. Lawrence as the voice of Plankton / Plank - Ton, Mr.
Krabs' arch - rival and Karen's husband Jill Talley as the voice of Karen, Plankton's sentient computer sidekick and wife Carolyn Lawrence as the voice of Sandy
Cheeks / The Rodent, a squirrel from Texas Mary Jo Catlett as the voice of Mrs. Puff, SpongeBob's boating school teacher Lori Alan as the voice of Pearl Krabs,
a teenage whale who is Mr.
</item 84>

<item 85>
Live and Beyond
Live And Beyond is the first, live album by Eric Johnson's side-project Alien Love Child. The album was recorded in 2000, Texas and features Chris Maresh on
bass guitar and Bill Maddox on drums with guest vocals by Malford Milligan. It also features one studio recorded track, "World of Trouble". The song "Rain"
written by Chris Maresh was nominated for a Grammy Award for Best Pop Instrumental Performance in 2002.
</item 85>

<item 86>
Of Rivers and Religion
Of Rivers and Religion is an album by American folk musician John Fahey, released in 1972. It was his first recording on a major label (Reprise Records) and is
credited to John Fahey and His Orchestra. It marked a significant change from Fahey's previous releases, incorporating a backing band and performing songs and
arrangements in a Dixieland jazz style. Although Time picked it as one of the Top Ten albums of 1972, it was also a difficult album to market and had little
enthusiasm at Reprise.
</item 86>

<item 87>
Write This Down (band)
Write This Down is an American Christian rock band from Minneapolis, Minnesota. Formed in 2005, the band consists of vocalists and guitarists Nate Rockwell and
Mike Kuwica, bassist Nick Lombardo and drummer Chad Nichols. Their music has been featured on Internet-based radio stations, receiving regular rotation on
RadioU and ChristianRock.Net. On May 10, 2010, their album, "Write This Down", peaked at No. 45 on "Billboard's" Christian Albums chart.
</item 87>

<item 88>
List of Family Guy cast members
Alex Borstein voices Lois Griffin, Asian correspondent Tricia Takanawa, Loretta Brown and Lois' mother Barbara Pewterschmidt. Borstein was asked to provide a
voice for the pilot while she was working on MADtv. She had not met MacFarlane or seen any of his artwork and said it was ``really sight unseen ''. At the time,
Borstein performed in a stage show in Los Angeles, in which she played a redhead mother whose voice she had based on one of her cousins. The voice was
originally slower (and deeper for the original series), but when MacFarlane heard it, he replied`` Make it a little less fucking annoying... and speed it up, or
every episode will last four hours.''
</item 88>

<item 89>
L.A. Guns
L.A. Guns are an American hard rock band from Los Angeles, California, formed in 1983. As of 2017, the lineup consists of Phil Lewis (lead vocals, rhythm
guitar), Tracii Guns (guitar), Michael Grant (guitar), Johnny Martin (bass, backing vocals) and Shane Fitzgibbon (drums). The first incarnation of the group was
formed by Tracii Guns in 1983 and merged with fellow Los Angeles group Hollywood Rose to form Guns N 'Roses in 1984. In 1985, the group was reformed by Guns and
singer Paul Black adding Mick Cripps and Nickey Alexander. Black would soon be replaced by former Girl singer Phil Lewis while former Faster Pussycat bassist
Kelly Nickels was added to the group. Later, Alexander would be replaced by former W.A.S.P. drummer Steve Riley with this being known as the ``classic lineup
''of L.A. Guns. They achieved moderate chart success in the late 1980s and early 1990s. However, the group went through numerous lineup changes (with Riley
being the most consistent member) and failed to regain mainstream attention.
</item 89>

<item 90>
United States Fish and Wildlife Service
The USFWS originated in 1871 as the United States Commission on Fish and Fisheries, more commonly referred to as the United States Fish Commission, created by
the United States Congress with the purpose of studying and recommending solutions to a noted decline in the stocks of food fish. Spencer Fullerton Baird was
appointed its first commissioner. In 1903, the Fish Commission was reorganized as the United States Bureau of Fisheries.
</item 90>

<item 91>
Mizraab
Mizraab (Urdu: مضراب, literal English translation: "a plectrum made by hand from a continuous strand of iron used to strike the strings of the sitar") is a
progressive rock and metal band from Karachi, Sindh, Pakistan, formed in 1997. Founded by vocalist, lead guitarist and songwriter, Faraz Anwar, the band's
initial line-up was with Faraz Anwar on vocals, Khalid Khan on bass and Akhtar Qayyum on percussions, since then there had been many changes in the line-up the
only consistent member being Faraz himself. The band have been influential on many contemporary musical artists, and have gained a large cult following despite
garnering little radio or music video airplay.
</item 91>

<item 92>
Danko Jones
Danko Jones is a Canadian rock trio from Toronto, Ontario. The band consists of Danko Jones (vocals/guitar), John 'JC' Calabrese (bass guitar) and Rich Knox
(drums). The band's rock music includes elements of punk and they are known for their humorous lyrics and energetic live shows.
</item 92>

<item 93>
Pike Place Fish Market
The Pike Place Fish Market, founded in 1930, is an open air fish market located in Seattle, Washington's Pike Place Market, at the corner of Pike Street and
Pike Place. It is known for their tradition of fishmongers throwing fish that customers have purchased, before they are wrapped. After nearing bankruptcy in
1986, the fish market owner and employees decided to become "world famous", changing their way of doing business by introducing their flying fish, games, and
customer performances. Four years later, they were featured repeatedly in the national media and television shows. The store is now a popular tourist
destination in Seattle, attracting up to 10,000 daily visitors, and is often billed as world-famous.
</item 93>

<item 94>
A Fistful of Alice
A Fistful of Alice is a live album by Alice Cooper. It was released in 1997, and was recorded the previous year at Sammy Hagar's Cabo Wabo club in Cabo San
Lucas, Mexico. Slash plays guitar for part of the album (returning the favor after Cooper guested on "The Garden from the 1991 Guns N' Roses album "Use Your
Illusion I") and Cooper says before the song "Desperado" that it was written about Jim Morrison, who died in 1971, the same year Cooper wrote the song. Also
featured in the album are Rob Zombie on vocals and Sammy Hagar on guitar. The only song from the show that has not been commercially released is the title track
from 1991's "Hey Stoopid". The last song, "Is Anyone Home?", is a studio recording recorded specifically for the album.
</item 94>

<item 95>
Seattle
Seattle is considered the home of grunge music, having produced artists such as Nirvana, Soundgarden, Alice in Chains, Pearl Jam, and Mudhoney, all of whom
reached international audiences in the early 1990s. The city is also home to such varied artists as avant-garde jazz musicians Bill Frisell and Wayne Horvitz,
hot jazz musician Glenn Crytzer, hip hop artists Sir Mix-a-Lot, Macklemore, Blue Scholars, and Shabazz Palaces, smooth jazz saxophonist Kenny G, classic rock
staples Heart and Queensrÿche, and alternative rock bands such as Foo Fighters, Harvey Danger, The Presidents of the United States of America, The Posies,
Modest Mouse, Band of Horses, Death Cab for Cutie, and Fleet Foxes. Rock musicians such as Jimi Hendrix, Duff McKagan, and Nikki Sixx spent their formative
years in Seattle.
</item 95>

<item 96>
Jane's Addiction
Jane's Addiction is an American rock band from Los Angeles, formed in 1985. The band consists of vocalist Perry Farrell, guitarist Dave Navarro, drummer Stephen
Perkins and bassist Chris Chaney.
</item 96>

<item 97>
Saturday Night Live (season 5)
To keep the show going, Lorne Michaels upgraded many of the show's writers to featured cast member status: Peter Aykroyd (Dan's brother), Jim Downey, Brian
Doyle-Murray (Bill's brother), Don Novello, Tom Schiller and Alan Zweibel. Band leader Paul Shaffer also joined the cast, becoming the first person from the
"SNL" band to become a cast member. Harry Shearer joined the show as a featured cast member and was promoted to repertory status during the season.
</item 97>

<item 98>
Comfortably Numb
After leaving Pink Floyd, Waters first performed ``Comfortably Numb ''at the 1990 concert staging of The Wall -- Live in Berlin on 21 July 1990. The event's
purpose was to commemorate the fall of the Berlin Wall. Roger Waters sang lead, Van Morrison sang Gilmour's vocal parts backed by Rick Danko and Levon Helm of
The Band, with guitar solos by Rick Di Fonzo and Snowy White, and backup by the Rundfunk Orchestra & Choir. This version was used in the Academy Award - winning
2006 film The Departed, directed by Martin Scorsese. It is also heard in the TV show episode of The Sopranos, titled`` Kennedy and Heidi'', when Christopher
Moltisanti plays The Departed soundtrack on his car stereo before a serious accident. Van Morrison's 2007 compilation album, Van Morrison at the Movies --
Soundtrack Hits includes this version.
</item 98>

<item 99>
Fish Islands
The Fish Islands () are a group of small islands lying in the northern part of the entrance to Holtedahl Bay, off the west coast of Graham Land, Antarctica.
They were discovered and named by the British Graham Land Expedition, 1934–37, under John Rymill.
</item 99>

<item 100>
Small Factory
Small Factory was an American indie rock band formed in 1991 and based in Providence, R.I.. The group was well regarded as an exemplar of 1990s indie rock
although they never achieved great success or influence. The band broke up in 1995, and Dave Auchenbach formed Flora Street, while the other two members
continued working together as The Godrays. Phoebe Summersquash later voiced a character on the TV series Downtown, and in 2005 appeared in Sarah Silverman's
film "Jesus Is Magic." Alex Kemp moved to Chicago and formed the band Assassins with Joe Cassidy, Aaron Miller, Merritt Lear and David Golitko. After signing
with the major label Arista, the album was subsequently never released as the label's president L.A. Reid was fired and the holding company, BMG, briefly closed
the company.
</item 100>
=== END ITEM id=dc9ef4bac00aa21f ===

=== ITEM id=b19a5502c5dd7d8c ===
Gold sentences and facts:
Sentence 0: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 0.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 0.1: The Al Saud, the Saudi royal family, emerged as minor tribal rulers in Najd in central Arabia.
  Fact 0.2: From the mid-18th century, the Al Saud were imbued with the religious zeal of the Wahhabi Islamic movement.
  Fact 0.3: From the mid-18th century, the Al Saud became aggressively expansionist.
  Fact 0.4: Over the following 150 years, the extent of the Al Saud territory fluctuated.
  Fact 0.5: Between 1902 and 1927, Abdulaziz, the Al Saud leader, carried out a series of wars of conquest.
  Fact 0.6: The wars of conquest by Abdulaziz resulted in his establishing the Kingdom of Saudi Arabia in 1930.
Sentence 1: The World or The World Islands, (Arabic: جزر العالم; "Juzur al-Ālam") is an artificial archipelago of various small islands constructed in the rough shape of a world map, located in the waters of the Persian Gulf, off the coast of Dubai, United Arab Emirates. The World islands are composed mainly of sand dredged from Dubai's shallow coastal waters, and are one of several artificial island developments in Dubai. The World's developer is Nakheel Properties, and the project was originally conceived by Sheikh Mohammed bin Rashid Al Maktoum, the ruler of Dubai. The actual construction was done by two Dutch (joint venture) specialist companies, Van Oord and Boskalis. The same companies also created the Palm Jumeirah.
  Fact 1.0: The World, also called The World Islands, is an artificial archipelago of various small islands.
  Fact 1.1: The World islands are constructed in the rough shape of a world map.
  Fact 1.2: The World islands are located in the waters of the Persian Gulf, off the coast of Dubai, United Arab Emirates.
  Fact 1.3: The World islands are composed mainly of sand dredged from Dubai's shallow coastal waters.
  Fact 1.4: The World islands are one of several artificial island developments in Dubai.
  Fact 1.5: The World's developer is Nakheel Properties.
  Fact 1.6: The World project was originally conceived by Sheikh Mohammed bin Rashid Al Maktoum, the ruler of Dubai.
  Fact 1.7: The actual construction of The World was done by two Dutch (joint venture) specialist companies, Van Oord and Boskalis.
  Fact 1.8: The same companies, Van Oord and Boskalis, also created the Palm Jumeirah.
Sentence 2: Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل ‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally. The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 2.0: Israel is a country in the Middle East.
  Fact 2.1: Israel is officially the State of Israel.
  Fact 2.2: Israel is on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea.
  Fact 2.3: Israel has a land border with Lebanon to the north.
  Fact 2.4: Israel has a land border with Syria to the northeast.
  Fact 2.5: Israel has a land border with Jordan on the east.
  Fact 2.6: Israel has land borders with the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively.
  Fact 2.7: Israel has a land border with Egypt to the southwest.
  Fact 2.8: The country contains geographically diverse features within its relatively small area.
  Fact 2.9: Israel's economy and technology center is Tel Aviv.
  Fact 2.10: Israel's seat of government and proclaimed capital is Jerusalem.
  Fact 2.11: The state's sovereignty over East Jerusalem is not recognised internationally.
  Fact 2.12: The population of Israel was estimated in 2017 to be 8,777,580 people.
  Fact 2.13: In 2017, 74.7% of Israel's population was Jewish.
  Fact 2.14: In 2017, 20.8% of Israel's population was Arab.
  Fact 2.15: In 2017, 4.5% of Israel's population was other.
Sentence 3: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 3.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 3.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 3.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 3.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 3.4: The kingdom's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 3.5: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 3.6: Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 3.7: Because the boundaries are undefined, the exact size of the country remains unknown.
  Fact 3.8: Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 3.9: The Saudi government estimate of the country's area is 2,217,949 square kilometres.
  Fact 3.10: Other reputable estimates of the country's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 3.11: Less than 1% of the total area is suitable for cultivation.
  Fact 3.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.

Retrieved items:
<item 1>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf of Mexico basin is roughly oval and is approximately 810
nautical miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida
Straits between the U.S. and Cuba, and with the Caribbean Sea (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and
Cuba. With the narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km
(615,000 sq mi). Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion
Imperial gallons, 660 quadrillion US gallons, 2.5 million km or 600,000 cu mi). The Gulf of Mexico is one of the most important offshore petroleum production
regions in the world, comprising one - sixth of the United States' total production.
</item 1>

<item 2>
Opening of the North Atlantic Ocean
Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland
Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift
around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North
America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa
separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of
breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to
expand.
</item 2>

<item 3>
Geology
Some modern scholars, such as Fielding H. Garrison, are of the opinion that the origin of the science of geology can be traced to Persia after the Muslim
conquests had come to an end. Abu al-Rayhan al-Biruni (973–1048 CE) was one of the earliest Persian geologists, whose works included the earliest writings on
the geology of India, hypothesizing that the Indian subcontinent was once a sea. Drawing from Greek and Indian scientific literature that were not destroyed by
the Muslim conquests, the Persian scholar Ibn Sina (Avicenna, 981–1037) proposed detailed explanations for the formation of mountains, the origin of
earthquakes, and other topics central to modern geology, which provided an essential foundation for the later development of the science. In China, the polymath
Shen Kuo (1031–1095) formulated a hypothesis for the process of land formation: based on his observation of fossil animal shells in a geological stratum in a
mountain hundreds of miles from the ocean, he inferred that the land was formed by erosion of the mountains and by deposition of silt.
</item 3>

<item 4>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 4>

<item 5>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 5>

<item 6>
Israel
It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of
Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It
contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the
self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally
unrecognized.[note 1]
</item 6>

<item 7>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 7>

<item 8>
The World (archipelago)
The World or The World Islands, (Arabic: جزر العالم; "Juzur al-Ālam") is an artificial archipelago of various small islands constructed in the rough shape of a
world map, located in the waters of the Persian Gulf, off the coast of Dubai, United Arab Emirates. The World islands are composed mainly of sand dredged from
Dubai's shallow coastal waters, and are one of several artificial island developments in Dubai. The World's developer is Nakheel Properties, and the project was
originally conceived by Sheikh Mohammed bin Rashid Al Maktoum, the ruler of Dubai. The actual construction was done by two Dutch (joint venture) specialist
companies, Van Oord and Boskalis. The same companies also created the Palm Jumeirah.
</item 8>

<item 9>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf's basin is roughly oval and is approximately 810 nautical
miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida Straits
between the U.S. and Cuba, and with the Caribbean (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and Cuba. With the
narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km (615,000 sq mi).
Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion Imperial gallons,
660 quadrillion US gallons, 2.5 million km or 600,000 cu mi).
</item 9>

<item 10>
Geography of Iran
Geographically, Iran is located in West Asia and borders the Caspian Sea, Persian Gulf, and Gulf of Oman. Its mountains have helped to shape both the political
and the economic history of the country for several centuries. The mountains enclose several broad basins, on which major agricultural and urban settlements are
located. Until the 20th century, when major highways and railroads were constructed through the mountains to connect the population centers, these basins tended
to be relatively isolated from one another.
</item 10>
=== END ITEM id=b19a5502c5dd7d8c ===
