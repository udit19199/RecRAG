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

This file has 7 items.

=== ITEM id=90558c4e891b2639 ===
Gold sentences and facts:
Sentence 0: Most historians[who?] consider Caliph Muawiyah (661–80) to have been the second ruler of the Umayyad dynasty, even though he was the first to assert the Umayyads' right to rule on a dynastic principle. It was really the caliphate of Uthman Ibn Affan (644–656), a member of Umayyad clan himself, that witnessed the revival and then the ascendancy of the Umayyad clan to the corridors of power. Uthman placed some of the trusted members of his clan at prominent and strong positions throughout the state. Most notable was the appointment of Marwan ibn al-Hakam, Uthman's first cousin, as his top advisor, which created a stir among the Hashimite companions of Muhammad, as Marwan along with his father Al-Hakam ibn Abi al-'As had been permanently exiled from Medina by Muhammad during his lifetime. Uthman also appointed as governor of Kufa his half-brother, Walid ibn Uqba, who was accused by Hashmites of leading prayer while under the influence of alcohol. Uthman also consolidated Muawiyah's governorship of Syria by granting him control over a larger area and appointed his foster brother Abdullah ibn Saad as the Governor of Egypt. However, since Uthman never named an heir, he cannot be considered the founder of a dynasty.
  Fact 0.0: Most historians consider Caliph Muawiyah (661–80) to have been the second ruler of the Umayyad dynasty.
  Fact 0.1: Caliph Muawiyah was the first to assert the Umayyads' right to rule on a dynastic principle.
  Fact 0.2: The caliphate of Uthman Ibn Affan (644–656) witnessed the revival of the Umayyad clan.
  Fact 0.3: The caliphate of Uthman Ibn Affan (644–656) witnessed the ascendancy of the Umayyad clan to the corridors of power.
  Fact 0.4: Uthman Ibn Affan was a member of the Umayyad clan.
  Fact 0.5: Uthman placed some trusted members of his clan at prominent and strong positions throughout the state.
  Fact 0.6: Uthman appointed Marwan ibn al-Hakam, Uthman's first cousin, as his top advisor.
  Fact 0.7: The appointment of Marwan ibn al-Hakam created a stir among the Hashimite companions of Muhammad.
  Fact 0.8: Marwan ibn al-Hakam and his father Al-Hakam ibn Abi al-'As had been permanently exiled from Medina by Muhammad during his lifetime.
  Fact 0.9: Uthman appointed his half-brother Walid ibn Uqba as governor of Kufa.
  Fact 0.10: Hashmites accused Walid ibn Uqba of leading prayer while under the influence of alcohol.
  Fact 0.11: Uthman consolidated Muawiyah's governorship of Syria by granting him control over a larger area.
  Fact 0.12: Uthman appointed his foster brother Abdullah ibn Saad as Governor of Egypt.
  Fact 0.13: Uthman never named an heir.
  Fact 0.14: Uthman cannot be considered the founder of a dynasty because he never named an heir.
Sentence 1: Mu'awiyah introduced postal service, Abd al-Malik extended it throughout his empire, and Walid made full use of it. The Umayyad Caliph Abd al-Malik developed a regular postal service. Umar bin Abdul-Aziz developed it further by building caravanserais at stages along the Khurasan highway. Relays of horses were used for the conveyance of dispatches between the caliph and his agents and officials posted in the provinces. The main highways were divided into stages of 12 miles (19 km) each and each stage had horses, donkeys or camels ready to carry the post. Primarily the service met the needs of Government officials, but travellers and their important dispatches were also benefitted by the system. The postal carriages were also used for the swift transport of troops. They were able to carry fifty to a hundred men at a time. Under Governor Yusuf bin Umar, the postal department of Iraq cost 4,000,000 dirhams a year.
  Fact 1.0: Mu'awiyah introduced postal service.
  Fact 1.1: Abd al-Malik extended postal service throughout his empire.
  Fact 1.2: Walid made full use of the postal service.
  Fact 1.3: Abd al-Malik was an Umayyad Caliph who developed a regular postal service.
  Fact 1.4: Umar bin Abdul-Aziz developed the postal service further by building caravanserais at stages along the Khurasan highway.
  Fact 1.5: Relays of horses were used for the conveyance of dispatches between the caliph and his agents and officials posted in the provinces.
  Fact 1.6: The main highways were divided into stages of 12 miles (19 km) each.
  Fact 1.7: Each stage had horses, donkeys or camels ready to carry the post.
  Fact 1.8: The postal service primarily met the needs of Government officials.
  Fact 1.9: Travellers and their important dispatches were also benefitted by the postal system.
  Fact 1.10: The postal carriages were used for the swift transport of troops.
  Fact 1.11: The postal carriages were able to carry fifty to a hundred men at a time.
  Fact 1.12: Under Governor Yusuf bin Umar, the postal department of Iraq cost 4,000,000 dirhams a year.

Retrieved items:
<item 1>
Umayyad Caliphate
Most historians[who?] consider Caliph Muawiyah (661–80) to have been the second ruler of the Umayyad dynasty, even though he was the first to assert the
Umayyads' right to rule on a dynastic principle. It was really the caliphate of Uthman Ibn Affan (644–656), a member of Umayyad clan himself, that witnessed the
revival and then the ascendancy of the Umayyad clan to the corridors of power. Uthman placed some of the trusted members of his clan at prominent and strong
positions throughout the state. Most notable was the appointment of Marwan ibn al-Hakam, Uthman's first cousin, as his top advisor, which created a stir among
the Hashimite companions of Muhammad, as Marwan along with his father Al-Hakam ibn Abi al-'As had been permanently exiled from Medina by Muhammad during his
lifetime. Uthman also appointed as governor of Kufa his half-brother, Walid ibn Uqba, who was accused by Hashmites of leading prayer while under the influence
of alcohol.
</item 1>

<item 2>
Mu'awiya ibn Hisham
Mu'awiya ibn Hisham () was an Arab general, the son of the Umayyad Caliph Hisham ibn Abd al-Malik (r. 723–743), who distinguished himself in the Arab–Byzantine
Wars. His son, Abd al-Rahman ibn Mu'awiya, was the founder of the Emirate of Córdoba and the Umayyad line of al-Andalus.
</item 2>

<item 3>
Umayyad Caliphate
Uthman also consolidated Muawiyah's governorship of Syria by granting him control over a larger area and appointed his foster brother Abdullah ibn Saad as the
Governor of Egypt. However, since Uthman never named an heir, he cannot be considered the founder of a dynasty.
</item 3>

<item 4>
Umayyad Caliphate
Conflicts over Uthman's policies led to his murder in 656. Ali, the cousin and son - in - law of Muhammad, became caliph and moved his capital from Medina to
Kufa. He soon met with resistance from several factions, especially from Muawiyah, the governor of Syria, who wanted Uthman's murderers arrested. Muhammad's
wife, Aisha, and two companions of Muhammad, Talhah and Al - Zubayr, supported this demand. The conflict resulted in the First Fitna (``civil war '') from 656
until 661. Ali was victorious against Aisha in the Battle of the Camel in 656 but the Battle of Siffin (July 657) against Muawiyah was inconclusive. Ali's
position als Caliph was weakened when he first agreed to an arbitration but then refused to accept the verdict, that both Ali and Muawiyah should step down and
a new Caliph be chosen. In 661, the most vociferous opponents of the arbitration, the Kharijites, tried to kill both rivals; while Ali was killed, the attempt
on Muawiyah failed.
</item 4>

<item 5>
Umayyad Caliphate
Around 746, Abu Muslim assumed leadership of the Hashimiyya in Khurasan. In 747, he successfully initiated an open revolt against Umayyad rule, which was
carried out under the sign of the black flag. He soon established control of Khurasan, expelling its Umayyad governor, Nasr ibn Sayyar, and dispatched an army
westwards. Kufa fell to the Hashimiyya in 749, the last Umayyad stronghold in Iraq, Wasit, was placed under siege, and in November of the same year Abu al-Abbas
was recognized as the new caliph in the mosque at Kufa.[citation needed] At this point Marwan mobilized his troops from Harran and advanced toward Iraq. In
January 750 the two forces met in the Battle of the Zab, and the Umayyads were defeated. Damascus fell to the Abbasids in April, and in August, Marwan was
killed in Egypt.
</item 5>

<item 6>
Portugal
After defeating the Visigoths in only a few months, the Umayyad Caliphate started expanding rapidly in the peninsula. Beginning in 711, the land that is now
Portugal became part of the vast Umayyad Caliphate's empire of Damascus, which stretched from the Indus river in the Indian sub-continent (now Pakistan) up to
the South of France, until its collapse in 750. That year the west of the empire gained its independence under Abd-ar-Rahman I with the establishment of the
Emirate of Córdoba. After almost two centuries, the Emirate became the Caliphate of Córdoba in 929, until its dissolution a century later in 1031 into no less
than 23 small kingdoms, called Taifa kingdoms.
</item 6>

<item 7>
Umayyad Caliphate
Mu'awiyah introduced postal service, Abd al-Malik extended it throughout his empire, and Walid made full use of it. The Umayyad Caliph Abd al-Malik developed a
regular postal service. Umar bin Abdul-Aziz developed it further by building caravanserais at stages along the Khurasan highway. Relays of horses were used for
the conveyance of dispatches between the caliph and his agents and officials posted in the provinces. The main highways were divided into stages of 12 miles (19
km) each and each stage had horses, donkeys or camels ready to carry the post. Primarily the service met the needs of Government officials, but travellers and
their important dispatches were also benefitted by the system. The postal carriages were also used for the swift transport of troops. They were able to carry
fifty to a hundred men at a time. Under Governor Yusuf bin Umar, the postal department of Iraq cost 4,000,000 dirhams a year.
</item 7>

<item 8>
Umayyad Caliphate
Ali's son Hasan (the second Imam for the Shias), accepted Muawiyah as Caliph on the condition that he be just to the people and keep them safe and secure, and
that he not establish a dynasty to rule after his death. In spite of the latter condition, this marked the beginning of the Umayyad dynasty, with its capital in
Damascus.
</item 8>

<item 9>
Umayyad Caliphate
Ali was assassinated in 661 by a Kharijite partisan. Six months later in the same year, in the interest of peace, Hasan ibn Ali, highly regarded for his wisdom
and as a peacemaker, and the Second Imam for the Shias, and the grandson of Muhammad, made a peace treaty with Muawiyah I. In the Hasan-Muawiya treaty, Hasan
ibn Ali handed over power to Muawiya on the condition that he be just to the people and keep them safe and secure, and after his death he not establish a
dynasty. This brought to an end the era of the Rightly Guided Caliphs for the Sunnis, and Hasan ibn Ali was also the last Imam for the Shias to be a Caliph.
Following this, Mu'awiyah broke the conditions of the agreement and began the Umayyad dynasty, with its capital in Damascus.
</item 9>

<item 10>
Umayyad Caliphate
The Umayyads have met with a largely negative reception from later Islamic historians, who have accused them of promoting a kingship (mulk, a term with
connotations of tyranny) instead of a true caliphate (khilafa). In this respect it is notable that the Umayyad caliphs referred to themselves not as khalifat
rasul Allah ("successor of the messenger of God", the title preferred by the tradition), but rather as khalifat Allah ("deputy of God"). The distinction seems
to indicate that the Umayyads "regarded themselves as God's representatives at the head of the community and saw no need to share their religious power with, or
delegate it to, the emergent class of religious scholars." In fact, it was precisely this class of scholars, based largely in Iraq, that was responsible for
collecting and recording the traditions that form the primary source material for the history of the Umayyad period. In reconstructing this history, therefore,
it is necessary to rely mainly on sources, such as the histories of Tabari and Baladhuri, that were written in the Abbasid court at Baghdad.
</item 10>
=== END ITEM id=90558c4e891b2639 ===

=== ITEM id=1083cfeb8c8b5580 ===
Gold sentences and facts:
Sentence 0: True Grit is a 1969 American western film. It is the first film adaptation of Charles Portis' 1968 novel of the same name. The screenplay was written by Marguerite Roberts. The film was directed by Henry Hathaway and starred Kim Darby as Mattie Ross and John Wayne as U.S. Marshal Rooster Cogburn. Wayne won his only Academy Award for his performance in this film and reprised his role for the 1975 sequel Rooster Cogburn.
  Fact 0.0: True Grit is a 1969 American western film.
  Fact 0.1: True Grit is the first film adaptation of Charles Portis' 1968 novel of the same name.
  Fact 0.2: The screenplay of True Grit was written by Marguerite Roberts.
  Fact 0.3: True Grit was directed by Henry Hathaway.
  Fact 0.4: True Grit starred Kim Darby as Mattie Ross.
  Fact 0.5: True Grit starred John Wayne as U.S. Marshal Rooster Cogburn.
  Fact 0.6: John Wayne won his only Academy Award for his performance in True Grit.
  Fact 0.7: John Wayne reprised his role as Rooster Cogburn in the 1975 sequel Rooster Cogburn.
Sentence 1: Big Jim McLain is a 1952 political thriller film starring John Wayne and James Arness as HUAC investigators hunting down communists in the post-war Hawaii organized labor scene. Edward Ludwig directed.
  Fact 1.0: Big Jim McLain is a 1952 political thriller film starring John Wayne and James Arness as HUAC investigators hunting down communists in the post-war Hawaii organized labor scene.
  Fact 1.1: Edward Ludwig directed Big Jim McLain.

Retrieved items:
<item 1>
True Grit (1969 film)
True Grit is a 1969 American western film. It is the first film adaptation of Charles Portis' 1968 novel of the same name. The screenplay was written by
Marguerite Roberts. The film was directed by Henry Hathaway and starred Kim Darby as Mattie Ross and John Wayne as U.S. Marshal Rooster Cogburn. Wayne won his
only Academy Award for his performance in this film and reprised his role for the 1975 sequel Rooster Cogburn.
</item 1>

<item 2>
Robert M. Young (director)
Robert Milton Young, usually known as Robert M. Young (born November 22, 1924 in New York City, New York), is an American multi-award-winning screenwriter,
director, cinematographer and producer. In 1985 he was a member of the jury at the 14th Moscow International Film Festival. He has frequently cast Edward James
Olmos in his movies, directing him in "Alambrista!" (1977), "The Ballad of Gregorio Cortez" (1982), "Saving Grace" (1986), "Triumph of the Spirit" (1989),
"Talent for the Game" (1991), "Roosters" (1993), "Slave of Dreams" (1995) and "Caught" (1996). He produced Olmos's directorial debut, "American Me" (1992).
</item 2>

<item 3>
Rooster Cogburn (film)
Rooster Cogburn is a 1975 American Western adventure film directed by Stuart Millar and starring John Wayne (in his penultimate film), reprising his role as
U.S. Marshal Reuben J. "Rooster" Cogburn, and Katharine Hepburn. Written by Martha Hyer, based on the character Rooster Cogburn created by Charles McColl Portis
in his 1968 western novel "True Grit", the film is about an aging one-eyed lawman whose badge was recently suspended for a string of routine arrests that ended
in bloodshed. To earn back his badge, he is tasked with bringing down a ring of bank robbers that has hijacked a wagon shipment of nitroglycerin. He is helped
by a spinster searching for her father's killer. "Rooster Cogburn" is a sequel to the 1969 film "True Grit".
</item 3>

<item 4>
Big Jim McLain
Big Jim McLain is a 1952 political thriller film starring John Wayne and James Arness as HUAC investigators hunting down communists in the post-war Hawaii
organized labor scene. Edward Ludwig directed.
</item 4>

<item 5>
Thomas Mitchell (actor)
Thomas John Mitchell (July 11, 1892 -- December 17, 1962) was an American actor. Among his most famous roles in a long career are those of Gerald O'Hara in Gone
with the Wind, Doc Boone in Stagecoach, Uncle Billy in It's a Wonderful Life and Mayor Jonas Henderson in High Noon. Mitchell was the first male actor to win an
Oscar, an Emmy, and a Tony Award.
</item 5>

<item 6>
True Grit (2010 film)
True Grit is a 2010 American Revisionist Western film directed, written, produced, and edited by the Coen brothers and executively produced by Steven Spielberg.
It is the second adaptation of Charles Portis' 1968 novel of the same name, which was previously released in 1969 starring John Wayne and Glen Campbell. This
version stars Hailee Steinfeld as Mattie Ross and Jeff Bridges as Deputy U.S. Marshal Reuben J. "Rooster" Cogburn, along with Matt Damon, Josh Brolin, and Barry
Pepper.
</item 6>

<item 7>
Two-Fisted Gentleman
Two-Fisted Gentleman is a 1936 American drama film directed by Gordon Wiles and starring James Dunn, June Clayworth and George McKay.
</item 7>

<item 8>
Mr. Smith Goes to Washington
The governor of an unnamed western state, Hubert ``Happy ''Hopper (Guy Kibbee), has to pick a replacement for recently deceased U.S. Senator Sam Foley. His
corrupt political boss, Jim Taylor (Edward Arnold), pressures Hopper to choose his handpicked stooge, while popular committees want a reformer, Henry Hill. The
governor's children want him to select Jefferson Smith (James Stewart), the head of the Boy Rangers. Unable to make up his mind between Taylor's stooge and the
reformer, Hopper decides to flip a coin. When it lands on edge -- and next to a newspaper story on one of Smith's accomplishments -- he chooses Smith,
calculating that his wholesome image will please the people while his naïveté will make him easy to manipulate.
</item 8>

<item 9>
True Grit (1969 film)
Frank Ross (John Pickard) is murdered by his hired hand, Tom Chaney (Jeff Corey). Ross's young daughter, Mattie (Kim Darby), travels to Fort Smith, Arkansas,
where she hires aging U.S. Marshal Reuben ``Rooster ''J. Cogburn (John Wayne) to bring Chaney in, raising his fee by shrewdly horse trading with Colonel
Stonehill (Strother Martin). Mattie has heard that Cogburn has`` true grit.'' She gives him a payment to track and capture Chaney, who has taken up with outlaw
``Lucky ''Ned Pepper (Robert Duvall) in Indian Territory (modern - day Oklahoma).
</item 9>

<item 10>
The Master Gunfighter
The Master Gunfighter is a film released in 1975 in Panavision, written and produced by Tom Laughlin, who also played the lead as Finley. "The Master
Gunfighter" is mainly a remake of the 1969 Japanese film "Goyokin", although the story revolves around a true incident in the early 1800s involving massacred
Indians that occurred in the vicinity of Goleta, California.
</item 10>
=== END ITEM id=1083cfeb8c8b5580 ===

=== ITEM id=7b2f56741bd0c000 ===
Gold sentences and facts:
Sentence 0: Cynthia Lillian Lennon ("née" Powell; 10 September 1939 – 1 April 2015) was the first wife of English musician John Lennon and mother of Julian Lennon. She grew up in the middle-class section of Hoylake, on the Wirral Peninsula in North West England. At the age of 12, she was accepted into the Junior Art School and was later enrolled in the Liverpool College of Art. John Lennon also attended the college; a meeting with Powell in a calligraphy class led to their relationship.
  Fact 0.0: Cynthia Lillian Lennon (née Powell) was born on 10 September 1939.
  Fact 0.1: Cynthia Lillian Lennon died on 1 April 2015.
  Fact 0.2: Cynthia Lillian Lennon was the first wife of English musician John Lennon.
  Fact 0.3: Cynthia Lillian Lennon was the mother of Julian Lennon.
  Fact 0.4: Cynthia Lillian Lennon grew up in the middle-class section of Hoylake.
  Fact 0.5: Hoylake is on the Wirral Peninsula in North West England.
  Fact 0.6: Cynthia Lillian Lennon was accepted into the Junior Art School at the age of 12.
  Fact 0.7: Cynthia Lillian Lennon was later enrolled in the Liverpool College of Art.
  Fact 0.8: John Lennon also attended the Liverpool College of Art.
  Fact 0.9: A meeting between Cynthia Lillian Lennon and John Lennon in a calligraphy class led to their relationship.
Sentence 1: ``Hey Jude ''is a song by the English rock band the Beatles, written by Paul McCartney and credited to Lennon -- McCartney. The ballad evolved from`` Hey Jules'', a song McCartney wrote to comfort John Lennon's son, Julian, during his parents' divorce. ``Hey Jude ''begins with a verse - bridge structure incorporating McCartney's vocal performance and piano accompaniment; further instrumentation is added as the song progresses. After the fourth verse, the song shifts to a fade - out coda that lasts for more than four minutes.
  Fact 1.0: "Hey Jude" is a song by the English rock band the Beatles.
  Fact 1.1: "Hey Jude" was written by Paul McCartney.
  Fact 1.2: "Hey Jude" is credited to Lennon–McCartney.
  Fact 1.3: The ballad "Hey Jude" evolved from "Hey Jules".
  Fact 1.4: "Hey Jules" was a song McCartney wrote to comfort John Lennon's son, Julian, during his parents' divorce.
  Fact 1.5: "Hey Jude" begins with a verse-bridge structure.
  Fact 1.6: The verse-bridge structure of "Hey Jude" incorporates McCartney's vocal performance and piano accompaniment.
  Fact 1.7: Further instrumentation is added to "Hey Jude" as the song progresses.
  Fact 1.8: After the fourth verse, "Hey Jude" shifts to a fade-out coda.
  Fact 1.9: The fade-out coda of "Hey Jude" lasts for more than four minutes.

Retrieved items:
<item 1>
Mama's Little Girl
"Mama's Little Girl" is a song by Paul McCartney that was taped in March 1972 during the "Red Rose Speedway" recording sessions.
</item 1>

<item 2>
Freedom (Paul McCartney song)
"Freedom" is a song written and recorded by Paul McCartney in response to the September 11 attacks in 2001. McCartney was in New York City at the time of the
attacks and witnessed the event while sitting in a plane parked on the tarmac at New York's John F. Kennedy Airport.
</item 2>

<item 3>
Hey Jude
``Hey Jude ''is a song by the English rock band the Beatles, written by Paul McCartney and credited to Lennon -- McCartney. The ballad evolved from`` Hey
Jules'', a song McCartney wrote to comfort John Lennon's son, Julian, during his parents' divorce. ``Hey Jude ''begins with a verse - bridge structure
incorporating McCartney's vocal performance and piano accompaniment; further instrumentation is added as the song progresses. After the fourth verse, the song
shifts to a fade - out coda that lasts for more than four minutes.
</item 3>

<item 4>
Lennon–McCartney
Lennon -- McCartney was the songwriting partnership between English musicians John Lennon (9 October 1940 -- 8 December 1980) and Paul McCartney (born 18 June
1942) of the Beatles. It is one of the best known and most successful musical collaborations in history, with the Beatles selling over 600 million records,
tapes and CDs as of 2004. Between 1962 and 1969, the partnership published approximately 180 jointly credited songs, of which the vast majority were recorded by
the Beatles, forming the bulk of their catalogue.
</item 4>

<item 5>
Cynthia Lennon
Cynthia Lillian Lennon ("née" Powell; 10 September 1939 – 1 April 2015) was the first wife of English musician John Lennon and mother of Julian Lennon. She grew
up in the middle-class section of Hoylake, on the Wirral Peninsula in North West England. At the age of 12, she was accepted into the Junior Art School and was
later enrolled in the Liverpool College of Art. John Lennon also attended the college; a meeting with Powell in a calligraphy class led to their relationship.
</item 5>

<item 6>
She's a Woman
``She's a Woman ''has been described as an example of the rock and roll and rhythm and blues genres. The song, penned mainly by Paul McCartney (Lennon helped
with the lyric and bridge) was his attempt at imitating the vocal style of Little Richard. This is why the song is in such a high register, even for McCartney's
tenor range. Some takes of the song (especially recordings of live concerts) feature an extended outro.
</item 6>

<item 7>
Michelle (song)
``Michelle ''is a love ballad by the Beatles, composed principally by Paul McCartney, with the middle eight co-written with John Lennon. It is featured on their
Rubber Soul album, released in December 1965. The song is unusual among Beatles recordings in that some of its lead vocals are in French, although`` Paperback
Writer'' contains the backing vocals ``Frère Jacques ''.`` Michelle'' won the Grammy Award for Song of the Year in 1967 and has since become one of the best
known and most often recorded of all Beatles songs.
</item 7>

<item 8>
Lennon–McCartney
Lennon -- McCartney (sometimes McCartney -- Lennon) was the songwriting partnership between English musicians John Lennon (9 October 1940 -- 8 December 1980)
and Paul McCartney (born 18 June 1942) of the Beatles. It is one of the best known and most successful musical collaborations in history, with the Beatles
selling over 600 million records, tapes and CDs as of 2004. Between 1962 and 1969, the partnership published approximately 180 jointly credited songs, of which
the vast majority were recorded by the Beatles, forming the bulk of their catalogue.
</item 8>

<item 9>
In My Life
``In My Life ''is a song by the Beatles released on the 1965 album Rubber Soul, and credited to Lennon -- McCartney. The song originated with John Lennon, but
Paul McCartney and Lennon later disagreed over the extent of their respective contribution to that song, specifically the melody. George Martin contributed the
piano solo bridge. It is ranked 23rd on Rolling Stone's`` The 500 Greatest Songs of All Time'' as well as fifth on their list of the Beatles' 100 Greatest
Songs. The song placed second on CBC's 50 Tracks. Mojo magazine named it the best song of all time in 2000.
</item 9>

<item 10>
I Saw Her Standing There
Paul McCartney -- lead vocals, bass, handclaps John Lennon -- rhythm guitar, harmony vocals, handclaps George Harrison -- lead guitar, handclaps Ringo Starr --
drums, handclaps
</item 10>
=== END ITEM id=7b2f56741bd0c000 ===

=== ITEM id=58b8e034d8d0cb3c ===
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
Ultimate Adventures
Ultimate Adventures was a six-issue comic book, written by Ron Zimmerman and drawn by Duncan Fegredo, and published by Marvel Comics. It starred Hawk-Owl and
Woody, two characters who were purposefully designed as blatant parodies of Batman and Robin. At the time of its publication, it was the only Ultimate title to
introduce characters who were not explicitly based on pre-existing Marvel characters. ("Ultimate Spider-Man" followed suit with Geldoff and the series "Ultimate
X-Men" has since added the characters of Syndicate and Magician.)
</item 1>

<item 2>
Iron Man
After issue # 99 (March 1968), the Tales of Suspense series was renamed Captain America. An Iron Man story appeared in the one - shot comic Iron Man and
Sub-Mariner (April 1968), before the ``Golden Avenger ''made his solo debut with Iron Man # 1 (May 1968). The series' indicia gives its copyright title Iron
Man, while the trademarked cover logo of most issues is The Invincible Iron Man. Artist George Tuska began a decade long association with the character with
Iron Man # 5 (Sept. 1968). Writer Mike Friedrich and artist Jim Starlin's brief collaboration on the Iron Man series introduced Mentor, Starfox, and Thanos in
issue # 55 (Feb. 1973). Friedrich scripted a metafictional story in which Iron Man visited the San Diego Comic Convention and met several Marvel Comics writers
and artists. He then wrote the multi-issue`` War of the Super-Villains'' storyline which ran through 1975.
</item 2>

<item 3>
Cosmic Boy
BULLET::::- Cosmic Boy, along with Saturn Girl and Lightning Lad, made his live-action debut in the eleventh episode of the eighth season of the CW series
"Smallville", portrayed by actor Ryan Kennedy. In the episode, Rokk is seen as the silent leader type. The most determined of the group, Rokk comes the closest
to killing Chloe Sullivan, only to be stopped by Clark Kent, who informs Rokk that any Legion inspired by him should never resort to murder. When the group does
defeat Brainiac by extracting him from Chloe - Rokk playing a crucial role as he magnetically extracts the particles of Brainiac from her body - Rokk changes
the Legion rules accordingly. Just before he leaves, Rokk warns Clark of the days ahead, telling him to be careful. Though mainly referred to as Rokk, Lightning
Lad calls him "Cos" at one point in the episode. He later returns in the season finale to give Clark a new Legion ring after his was destroyed in "Infamous" and
warns him that nothing can stop Doomsday from killing him. He gives Clark the ring and tells him to send Doomsday to the future, as the Legion is prepared to
fight him there.
</item 3>

<item 4>
Juggernaut (comics)
Juggernaut (Cain Marko) is a fictional character appearing in American comic books published by Marvel Comics. The character, who first appeared in "X-Men" #12
(July 1965), was created by writer Stan Lee and artist/co-writer Jack Kirby. He is the stepbrother of Professor X.
</item 4>

<item 5>
Iron Man
After issue # 99 (March 1968), the Tales of Suspense series was renamed Captain America. An Iron Man story appeared in the one - shot comic Iron Man and
Sub-Mariner (April 1968), before the ``Golden Avenger ''made his solo debut with The Invincible Iron Man # 1 (May 1968). The series' indicia gives its copyright
title Iron Man, while the trademarked cover logo of most issues is The Invincible Iron Man. Artist George Tuska began a decade long association with the
character with Iron Man # 5 (Sept. 1968). Writer Mike Friedrich and artist Jim Starlin's brief collaboration on the Iron Man series introduced Mentor, Starfox,
and Thanos in issue # 55 (Feb. 1973). Friedrich scripted a metafictional story in which Iron Man visited the San Diego Comic Convention and met several Marvel
Comics writers and artists. He then wrote the multi-issue`` War of the Super-Villains'' storyline which ran through 1975.
</item 5>

<item 6>
The Maxx
The Maxx is an American comic book series created by Sam Kieth in 1993 and originally published monthly by Image Comics, then collected in trade paperback by DC
Comic's Wildstorm imprint. Starting in November 2013, it has been republished by IDW with new colors and improved scans of the original artwork by Sam Kieth and
Jim Sinclair. The comic book, starring an eponymous purple hero, spawned an animated series on MTV. The first appearance of The Maxx was in "Primer" #5,
published by .
</item 6>

<item 7>
Cosmo's Cosmic Adventure
Cosmo's Cosmic Adventure: Forbidden Planet is a video game programmed by Todd Replogle and published by Apogee Software. It is a two-dimensional side-scrolling
platform game. Its working titles were "The Adventures of Zonk" and "Cosmo Kid from Space", but Stephen Hornback ultimately gave it the final name. The game was
released in mid March 1992 on the DOS platform.
</item 7>

<item 8>
Marvel Comics
While no other Timely character would achieve the success of these "big three", some notable heroes—many of which continue to appear in modern-day retcon
appearances and flashbacks—include the Whizzer, Miss America, the Destroyer, the original Vision, and the Angel. Timely also published one of humor cartoonist
Basil Wolverton's best-known features, "Powerhouse Pepper", as well as a line of children's funny-animal comics featuring popular characters like Super Rabbit
and the duo Ziggy Pig and Silly Seal.
</item 8>

<item 9>
Superman
Superman debuted as the cover feature of the anthology Action Comics # 1 (cover - dated June 1938 and published on April 18, 1938). The series was an immediate
success, and reader feedback showed it was because of the Superman character. In June 1939, Detective Comics began a sister series, Superman, dedicated
exclusively to the character. Action Comics eventually became dedicated to Superman stories too, and both it and Superman have been published without
interruption since 1938 (ignoring changes to the titles and numbering). A large number of other series and miniseries have been published as well. Superman has
also appeared as a regular or semi-regular character in a number of superhero team series, such as Justice League of America and World's Finest Comics, and in
spin - off series such as Supergirl. Sales of Action Comics and Superman declined steadily from the 1950s, but rose again starting in 1987. Superman # 75 (Nov
1992) sold over 6 million copies, making it the best - selling issue of a comic book of all time, thanks to a media sensation over the possibly permanent death
of the character in that issue.
</item 9>

<item 10>
Robin (character)
Robin is the name of several fictional superheroes appearing in American comic books published by DC Comics. The character was originally created by Bob Kane,
Bill Finger, and Jerry Robinson, to serve as a junior counterpart to the superhero Batman. The character's first incarnation, Dick Grayson, debuted in Detective
Comics # 38 (April 1940). Conceived as a way to attract young readership, Robin garnered overwhelmingly positive critical reception, doubling the sales of the
Batman titles. The early adventures of Robin included Star Spangled Comics # 65 -- 130 (1947 -- 1952), which was the character's first solo feature. Robin made
regular appearances in Batman related comic books and other DC Comics publications from 1940 through the early 1980s until the character set aside the Robin
identity and became the independent superhero Nightwing. The team of Batman and Robin has commonly been referred to as the Caped Crusaders or Dynamic Duo.
</item 10>
=== END ITEM id=58b8e034d8d0cb3c ===

=== ITEM id=cb5b72f6bb77386c ===
Gold sentences and facts:
Sentence 0: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 0.0: The Right Stuff Records is a reissue record label.
  Fact 0.1: The Right Stuff Records was part of EMI.
  Fact 0.2: EMI is now owned by Universal Music Group.
  Fact 0.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 1: MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
  Fact 1.0: MCA Records was an American record label owned by MCA Inc.
  Fact 1.1: MCA Inc. later gave way to the larger MCA Music Entertainment Group.
  Fact 1.2: MCA Music Entertainment Group is now Universal Music Group.
  Fact 1.3: MCA Records was part of MCA Music Entertainment Group until its dissolution in 2003.
  Fact 1.4: MCA Records' country division is MCA Nashville.
  Fact 1.5: MCA Nashville is a still active imprint of Universal Music Group Nashville.
Sentence 2: MCA Records picked up the reissue rights for "Con-Test", as well as Nash's "American Band-ages" in 1986, but the abrupt change in record labels led to a near-absence of promotion for both records.
  Fact 2.0: MCA Records picked up the reissue rights for 'Con-Test' in 1986.
  Fact 2.1: MCA Records picked up the reissue rights for Nash's 'American Band-ages' in 1986.
  Fact 2.2: The abrupt change in record labels led to a near-absence of promotion for both records.
Sentence 3: Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were reminiscent of the tears that Saint Monica shed over her son's early impiety.
  Fact 3.0: Santa Monica was long inhabited by the Tongva people.
  Fact 3.1: Santa Monica was called Kecheek in the Tongva language.
  Fact 3.2: The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà.
  Fact 3.3: The party of Gaspar de Portolà camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769.
  Fact 3.4: There are two different versions of the naming of the city.
  Fact 3.5: One version says the city was named in honor of the feast day of Saint Monica (mother of Saint Augustine).
  Fact 3.6: The feast day of Saint Monica is actually May 4.
  Fact 3.7: Another version says the city was named by Juan Crespí on account of a pair of springs.
  Fact 3.8: The pair of springs, the Kuruvungna Springs (Serra Springs), were reminiscent of the tears that Saint Monica shed over her son's early impiety.

Retrieved items:
<item 1>
Sony Music
Wallerstein, who was promoted at the end of 1947 from president to chairman of the record company, restored Columbia's status as a leading record company and
spearheaded the successful introduction of the long playing (LP) record before he retired as Columbia's chairman in 1951. James Conkling then became head of
Columbia Records. Also in 1951, Columbia severed its ties with the EMI-owned record label of the same name and began a UK distribution deal with Philips
Records, whereas Okeh Records continued to be distributed by EMI on the Columbia label.
</item 1>

<item 2>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 2>

<item 3>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 3>

<item 4>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 4>

<item 5>
Cargo Records (UK)
Cargo Records is a record label based in London, England, which distributes musical recordings in the United Kingdom and Europe. The company currently
distributes records in a wide variety of genres, both as a label in its own right and as a distributor for other independent record labels.
</item 5>

<item 6>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 6>

<item 7>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 7>

<item 8>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 8>

<item 9>
Hux Records
Hux Records is a British record label based in England, which was launched in 1998. They specialise in releasing old material, especially in unreleased BBC
recordings such as John Peel Sessions and BBC Radio 1 concerts. Hux has gained a reputation as an excellent independent record label, offering an eclectic
selection of classic archive recordings. Hux has also re-released recordings by such artists as Malcolm Morley's Sam Apple Pie and Help Yourself; and Man's
debut album, which was recorded in 1976 but not released latterly (the master tapes were lost and only discovered recently).
</item 9>

<item 10>
Randy Conrads
Randy Conrads attended Oregon State University, graduating in 1972 with a bachelor's degree in industrial engineering. Before founding Classmates Online, Inc.
Conrads worked for Boeing for twenty one years. Classmates.com became a very popular website and Conrads received many honors including eBusiness Report's 2001
Entrepreneur of the Year. After he left Classmates Online, Inc. Conrads went on to co-found RedWeek.com. He continues to work for this company.
</item 10>

<item 11>
Three Gut Records
Three Gut Records was a Guelph, Ontario, Canada based independent record label. It was founded in 1999 by Lisa Moran and Tyler Clarke Burke as a vehicle for
releasing albums by their friends; it became an influential player in Canadian music with the breakout success of the Constantines' self-titled 2001 release on
the label. Three Gut releases were distributed by Outside Music.
</item 11>

<item 12>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 12>

<item 13>
Con-Test
MCA Records picked up the reissue rights for "Con-Test", as well as Nash's "American Band-ages" in 1986, but the abrupt change in record labels led to a
near-absence of promotion for both records.
</item 13>

<item 14>
Ace Fu Records
Ace Fu Records is an independent record label founded in 1998 by Eric Speck. It is located in Williamsburg, Brooklyn. The label went on indefinite hiatus in
2007.
</item 14>

<item 15>
Jive Records
Jive Records was an American record label under the RCA Music Group formed in 1981 by Zomba Records. Formerly headquartered in New York City, the label was best
known for a string of successes with hip hop artists in the 1980s, and also in teen pop and boy bands during the 1990s and early 2000s.
</item 15>

<item 16>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 16>

<item 17>
Planet E Communications
Planet E Communications is an independent electronic music recording label that started in 1991 in Detroit, Michigan. The label is the brainchild of DJ/Producer
Carl Craig. Evolving from Craig’s desire to have creative independence from the major label industry, Planet E would manage, in a short time, to become one of
the most ground-breaking independent labels in the genre. When a number of independent techno camps entered a stage of dormancy, Planet E consistently released
music that mutated the conventional arrangements of the genre. Planet E has gained its burgeoning success by persistently experimenting with sound, expanding
the genre of electronic music beyond the commonplace landscape it has traveled.
</item 17>

<item 18>
Kontor Records
Kontor Records is a record label based in Hamburg, Germany. The label's artist roster includes ATB, Tiësto and Scooter. Jens Thele is the head manager of Kontor
and is also the manager of Scooter.
</item 18>

<item 19>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 19>

<item 20>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 20>
=== END ITEM id=cb5b72f6bb77386c ===

=== ITEM id=a0604a3497c66211 ===
Gold sentences and facts:
Sentence 0: The TSFSR existed from 1922 to 1936, when it was divided up into three separate entities (Armenian SSR, Azerbaijan SSR, and Georgian SSR). Armenians enjoyed a period of relative stability under Soviet rule. They received medicine, food, and other provisions from Moscow, and communist rule proved to be a soothing balm in contrast to the turbulent final years of the Ottoman Empire. The situation was difficult for the church, which struggled under Soviet rule. After the death of Vladimir Lenin, Joseph Stalin took the reins of power and began an era of renewed fear and terror for Armenians.
  Fact 0.0: The TSFSR existed from 1922 to 1936.
  Fact 0.1: The TSFSR was divided up into three separate entities in 1936.
  Fact 0.2: The three entities were the Armenian SSR, the Azerbaijan SSR, and the Georgian SSR.
  Fact 0.3: Armenians enjoyed a period of relative stability under Soviet rule.
  Fact 0.4: Armenians received medicine, food, and other provisions from Moscow.
  Fact 0.5: Communist rule proved to be a soothing balm in contrast to the turbulent final years of the Ottoman Empire.
  Fact 0.6: The situation was difficult for the church.
  Fact 0.7: The church struggled under Soviet rule.
  Fact 0.8: Joseph Stalin took the reins of power after the death of Vladimir Lenin.
  Fact 0.9: Stalin began an era of renewed fear and terror for Armenians.
Sentence 1: In response to the publication of the secret protocols and other secret German–Soviet relations documents in the State Department edition Nazi–Soviet Relations (1948), Stalin published Falsifiers of History, which included the claim that, during the Pact's operation, Stalin rejected Hitler's claim to share in a division of the world, without mentioning the Soviet offer to join the Axis. That version persisted, without exception, in historical studies, official accounts, memoirs and textbooks published in the Soviet Union until the Soviet Union's dissolution.
  Fact 1.0: Stalin published Falsifiers of History in response to the publication of the secret protocols and other secret German-Soviet relations documents in the State Department edition Nazi-Soviet Relations (1948).
  Fact 1.1: Falsifiers of History claimed that during the Pact's operation, Stalin rejected Hitler's claim to share in a division of the world.
  Fact 1.2: Falsifiers of History did not mention the Soviet offer to join the Axis.
  Fact 1.3: The version of history in Falsifiers of History persisted, without exception, in historical studies, official accounts, memoirs and textbooks published in the Soviet Union.
  Fact 1.4: That version persisted until the Soviet Union's dissolution.
Sentence 2: Under the 1977 Constitution of the Union of Soviet Socialist Republics (USSR), the Chairman of the Council of Ministers was the head of government and the Chairman of the Presidium of the Supreme Soviet was the head of state. The office of the Chairman of the Council of Ministers was comparable to a prime minister in the First World, whereas the office of the Chairman of the Presidium was comparable to a president in the First World. In the Soviet Union's seventy - year history there was no official leader of the Soviet Union office, but during most of that era there was a de facto top leader who usually led the country through the office of the Premier or the office of the General Secretary of the Communist Party of the Soviet Union (CPSU). In the ideology of Vladimir Lenin the head of the Soviet state was a collegiate body of the vanguard party (see What Is to Be Done?).
  Fact 2.0: Under the 1977 Constitution of the USSR, the Chairman of the Council of Ministers was the head of government.
  Fact 2.1: Under the 1977 Constitution of the USSR, the Chairman of the Presidium of the Supreme Soviet was the head of state.
  Fact 2.2: The office of Chairman of the Council of Ministers was comparable to a prime minister in the First World.
  Fact 2.3: The office of Chairman of the Presidium was comparable to a president in the First World.
  Fact 2.4: In the Soviet Union's seventy-year history there was no official leader of the Soviet Union office.
  Fact 2.5: During most of that era there was a de facto top leader who usually led the country through the office of the Premier or the office of the General Secretary of the Communist Party of the Soviet Union (CPSU).
  Fact 2.6: In Vladimir Lenin's ideology the head of the Soviet state was a collegiate body of the vanguard party.

Retrieved items:
<item 1>
Molotov–Ribbentrop Pact
In August 1940, the Soviet Union briefly suspended its deliveries under their commercial agreement after their relations were strained following disagreement
over policy in Romania, the Soviet war with Finland, Germany falling behind in its deliveries of goods under the pact and with Stalin worried that Hitler's war
with the West might end quickly after France signed an armistice. The suspension created significant resource problems for Germany. By the end of August,
relations improved again as the countries had redrawn the Hungarian and Romanian borders, settled some Bulgarian claims and Stalin was again convinced that
Germany would face a long war in the west with Britain's improvement in its air battle with Germany and the execution of an agreement between the United States
and Britain regarding destroyers and bases. However, in late August, Germany arranged its own occupation of Romania, targeting oil fields. The move raised
tensions with the Soviets, who responded that Germany was supposed to have consulted with the Soviet Union under Article III of the Molotov–Ribbentrop Pact.
</item 1>

<item 2>
Molotov–Ribbentrop Pact
[b] Imports of Soviet goods to Germany fell to 223 million Reichsmarks in 1934 as the more isolationist Stalinist regime asserted power and the abandonment of
post–World War I Treaty of Versailles military controls decreased Germany's reliance on Soviet imports.[clarification needed]
</item 2>

<item 3>
Molotov–Ribbentrop Pact
Stalin's invasion of Bukovina in 1940 violated the pact, as it went beyond the Soviet sphere of influence agreed with the Axis.
</item 3>

<item 4>
Molotov–Ribbentrop Pact
On 22 August, one day after the talks broke down with France and Britain, Moscow revealed that Ribbentrop would visit Stalin the next day. This happened while
the Soviets were still negotiating with the British and French missions in Moscow. With the Western nations unwilling to accede to Soviet demands, Stalin
instead entered a secret Nazi–Soviet pact. On 24 August a 10-year non-aggression pact was signed with provisions that included: consultation, arbitration if
either party disagreed, neutrality if either went to war against a third power, no membership of a group "which is directly or indirectly aimed at the other".
</item 4>

<item 5>
Molotov–Ribbentrop Pact
In an effort to demonstrate peaceful intentions toward Germany, on 13 April 1941, the Soviets signed a neutrality pact with Axis power Japan. While Stalin had
little faith in Japan's commitment to neutrality, he felt that the pact was important for its political symbolism, to reinforce a public affection for Germany.
Stalin felt that there was a growing split in German circles about whether Germany should initiate a war with the Soviet Union. Stalin did not know that Hitler
had been secretly discussing an invasion of the Soviet Union since summer 1940, and that Hitler had ordered his military in late 1940 to prepare for war in the
east regardless of the parties' talks of a potential Soviet entry as a fourth Axis Power.
</item 5>

<item 6>
Molotov–Ribbentrop Pact
Soviet propaganda and representatives went to great lengths to minimize the importance of the fact that they had opposed and fought against the Nazis in various
ways for a decade prior to signing the Pact. Upon signing the pact, Molotov tried to reassure the Germans of his good intentions by commenting to journalists
that "fascism is a matter of taste". For its part, Nazi Germany also did a public volte-face regarding its virulent opposition to the Soviet Union, though
Hitler still viewed an attack on the Soviet Union as "inevitable".[citation needed]
</item 6>

<item 7>
Molotov–Ribbentrop Pact
The Molotov -- Ribbentrop Pact, also known as the Nazi -- Soviet Pact, the German -- Soviet Non-aggression Pact or the Nazi German -- Soviet Pact of Aggression
(officially: Treaty of Non-aggression between Germany and the Union of Soviet Socialist Republics), was a neutrality pact between Nazi Germany and the Soviet
Union signed in Moscow on 23 August 1939 by foreign ministers Joachim von Ribbentrop and Vyacheslav Molotov, respectively. The pact was followed by the German -
Soviet Commercial Agreement in February 1940.
</item 7>

<item 8>
Molotov–Ribbentrop Pact
In response to the publication of the secret protocols and other secret German–Soviet relations documents in the State Department edition Nazi–Soviet Relations
(1948), Stalin published Falsifiers of History, which included the claim that, during the Pact's operation, Stalin rejected Hitler's claim to share in a
division of the world, without mentioning the Soviet offer to join the Axis. That version persisted, without exception, in historical studies, official
accounts, memoirs and textbooks published in the Soviet Union until the Soviet Union's dissolution.
</item 8>

<item 9>
Molotov–Ribbentrop Pact
The Molotov -- Ribbentrop Pact, also known as the Nazi -- Soviet Pact, the German -- Soviet Non-aggression Pact or the Nazi German - Soviet Pact of Aggression
(officially: Treaty of Non-aggression between Germany and the Union of Soviet Socialist Republics), was a neutrality pact between Nazi Germany and the Soviet
Union signed in Moscow on 23 August 1939 by foreign ministers Joachim von Ribbentrop and Vyacheslav Molotov, respectively. The pact was followed by the German -
Soviet Commercial Agreement in February 1940.
</item 9>

<item 10>
Molotov–Ribbentrop Pact
By the end of May, drafts were formally presented. In mid-June, the main Tripartite negotiations started. The discussion was focused on potential guarantees to
central and east European countries should a German aggression arise. The USSR proposed to consider that a political turn towards Germany by the Baltic states
would constitute an "indirect aggression" towards the Soviet Union. Britain opposed such proposals, because they feared the Soviets' proposed language could
justify a Soviet intervention in Finland and the Baltic states, or push those countries to seek closer relations with Germany. The discussion about a definition
of "indirect aggression" became one of the sticking points between the parties, and by mid-July, the tripartite political negotiations effectively stalled,
while the parties agreed to start negotiations on a military agreement, which the Soviets insisted must be entered into simultaneously with any political
agreement.
</item 10>
=== END ITEM id=a0604a3497c66211 ===

=== ITEM id=b463a514c79e7423 ===
Gold sentences and facts:
Sentence 0: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 0.0: MVP voting takes place before the postseason.
  Fact 0.1: MVP results are not announced until after the World Series.
  Fact 0.2: The BBWAA began polling three writers in each league city in 1938.
  Fact 0.3: The BBWAA reduced the number of writers polled per league city to two in 1961.
  Fact 0.4: The BBWAA does not offer a clear-cut definition of what 'most valuable' means.
  Fact 0.5: The BBWAA leaves the judgment of what 'most valuable' means to the individual voters.
Sentence 1: The 2018 Major League Baseball season began on March 29, 2018, and is scheduled to end on September 30. The Postseason will begin on October 2. The 2018 World Series is set to begin on October 23, and a potential Game 7 is scheduled on October 31.
  Fact 1.0: The 2018 Major League Baseball season began on March 29, 2018.
  Fact 1.1: The 2018 Major League Baseball season is scheduled to end on September 30.
  Fact 1.2: The Postseason will begin on October 2.
  Fact 1.3: The 2018 World Series is set to begin on October 23.
  Fact 1.4: A potential Game 7 of the 2018 World Series is scheduled on October 31.
Sentence 2: In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19 and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 19 and won 6, and the Cincinnati Reds have appeared in 9 and won 5.
  Fact 2.0: In the American League, the New York Yankees have played in 40 World Series and won 27.
  Fact 2.1: In the American League, the Philadelphia / Kansas City / Oakland Athletics have played in 14 World Series and won 9.
  Fact 2.2: In the American League, the Boston Red Sox have played in 12 World Series and won 8, including the first World Series.
  Fact 2.3: In the National League, the St. Louis Cardinals have appeared in 19 World Series and won 11.
  Fact 2.4: In the National League, the New York / San Francisco Giants have played in 20 World Series and won 8.
  Fact 2.5: In the National League, the Brooklyn / Los Angeles Dodgers have appeared in 19 World Series and won 6.
  Fact 2.6: In the National League, the Cincinnati Reds have appeared in 9 World Series and won 5.
Sentence 3: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders were officially renamed the Yankees in .
  Fact 3.0: The New York Yankees are an American professional baseball team.
  Fact 3.1: The New York Yankees are based in the New York City borough of the Bronx.
  Fact 3.2: The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division.
  Fact 3.3: The Yankees are one of two major league clubs based in New York City.
  Fact 3.4: The other major league club based in New York City is the National League (NL)'s New York Mets.
  Fact 3.5: In the season, the club began play in the AL as the Baltimore Orioles.
  Fact 3.6: The original Baltimore Orioles had no relation to the modern Baltimore Orioles.
  Fact 3.7: Frank Farrell and Bill Devery purchased the franchise that had ceased operations.
  Fact 3.8: Frank Farrell and Bill Devery moved the franchise to New York City.
  Fact 3.9: Frank Farrell and Bill Devery renamed the club the New York Highlanders.
  Fact 3.10: The Highlanders were officially renamed the Yankees in an unstated year.

Retrieved items:
<item 1>
Opening Day
Opening Day is the day on which professional baseball leagues begin their regular season. For Major League Baseball and most of the minor leagues, this day
typically falls during the first week of April.
</item 1>

<item 2>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 2>

<item 3>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 3>

<item 4>
Opening Day
Major League Baseball had most of its teams open the 2011 season on a Thursday (March 31) or Friday (April 1) rather than the traditional Monday, in order to
prevent the World Series from extending into November. Similarly, most teams opened the 2012 season on Thursday (April 5) or Friday (April 6). However,
subsequent seasons through 2017 returned to Monday openers for most teams. For the 2018 season, all 30 teams were scheduled to open the season on Thursday,
March 29 (the earliest domestic start for a regular season in MLB history, and the first time since 1968 that all major league teams were scheduled to start the
season on the same day, although two games were subsequently rained out and postponed to Friday, March 30).
</item 4>

<item 5>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 5>

<item 6>
Major League Baseball schedule
The Major League Baseball (MLB) season schedule consists of 162 games for each of the 30 teams in the American League (AL) and National League (NL), played over
approximately six months -- a total of 2,430 games, plus the postseason. The regular season runs from late March / early April to late September / early
October, followed by the postseason which can run to early November. The season begins with the official Opening Day, and, as of 2018, runs 261⁄2 weeks through
the last Sunday of September or first Sunday of October. One or more International Opener games may be scheduled outside the United States before the official
Opening Day. It is possible for a given team to play a maximum of 20 games in the postseason in a given year, provided the team is a wild card and advances to
each of the Division Series, Championship Series, and World Series with each series going the distance (5 games in the Division Series, 7 games in the League
Championship Series / World Series).
</item 6>

<item 7>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 7>

<item 8>
World Series Most Valuable Player Award
Willie Mays World Series MVP Award George Springer, 2017 World Series MVP Given for Annual Most Valuable Player of the World Series Country United States
Presented by Major League Baseball History First award 1955 Most recent George Springer, 2017 Houston Astros
</item 8>

<item 9>
Yankee Stadium
Before the official Opening Day against the Cleveland Indians on April 16, 2009, the Yankees hosted a two - game exhibition series at the stadium in early April
against the Chicago Cubs. Grady Sizemore of the Indians was the first player to hit a grand slam off of Yankee pitcher Dámaso Marte. The Indians and 2008 Cy
Young Award winner Cliff Lee spoiled the opening of the new stadium by winning 10 -- 2. Before the Yankees went to bat for the first time, the bat that Babe
Ruth used to hit his first home run at the old Yankee Stadium in 1923 was placed momentarily on home plate. Jorge Posada hit the first Yankee home run in the
new ballpark hitting his off Lee in the same game. Russell Branyan, while playing for the Seattle Mariners, was the first player to hit a home run off of the
Mohegan Sun Restaurant in center field.
</item 9>

<item 10>
List of Major League Baseball All-Star Games
Eighty - nine Major League Baseball All - Star Games have been played since the inaugural one in 1933. The American League (AL) leads the series with 44
victories; two games ended in ties. The National League (NL) has the longest winning streak of 11 games from 1972 -- 1982; the AL held a 13 - game unbeaten
streak from 1997 -- 2009 (including a tie in 2002). The AL previously dominated from 1933 to 1949, winning 12 of the first 16. The NL dominated from 1950 to
1987, winning 33 of 42 with 1 tie, including a stretch from 1963 to 1982 when they won 19 of 20. Since 1988 the AL has dominated, winning 24 of 31 with one tie.
In 2018 the AL took their first lead in the series since 1963.
</item 10>
=== END ITEM id=b463a514c79e7423 ===
