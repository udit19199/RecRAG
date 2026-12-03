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

=== ITEM id=a1d4762bd7a88b9c ===
Gold sentences and facts:
Sentence 0: Born in Kuala Lumpur, Malaysia, Chan is of Chinese descent and moved to Perth, Australia with his family when he was only 5 years old. He entered medical school at the University of Western Australia, but Chan continued to pursue the creative arts, studying ballet, contemporary dance, and jazz dance at the Western Australian Academy of Performing Arts. After graduating, he obtained his Fellowship in General Practice and worked as a General Practitioner for a few years before gaining a place in the renowned National Institute of Dramatic Art (NIDA) in Sydney (other graduates include: Mel Gibson, Cate Blanchett, Judy Davis, Baz Luhrmann and Hugo Weaving) where he obtained a Bachelor of Dramatic Arts in Acting. He is the co-founder of the Production Company "BananaMana Films" along with Christian Lee. Chan currently resides in Singapore.
  Fact 0.0: Chan was born in Kuala Lumpur, Malaysia.
  Fact 0.1: Chan is of Chinese descent.
  Fact 0.2: Chan moved to Perth, Australia with his family when he was only 5 years old.
  Fact 0.3: Chan entered medical school at the University of Western Australia.
  Fact 0.4: Chan continued to pursue the creative arts while in medical school.
  Fact 0.5: Chan studied ballet, contemporary dance, and jazz dance at the Western Australian Academy of Performing Arts.
  Fact 0.6: After graduating, Chan obtained his Fellowship in General Practice.
  Fact 0.7: Chan worked as a General Practitioner for a few years.
  Fact 0.8: Chan gained a place in the National Institute of Dramatic Art (NIDA) in Sydney.
  Fact 0.9: NIDA is renowned.
  Fact 0.10: Other NIDA graduates include Mel Gibson, Cate Blanchett, Judy Davis, Baz Luhrmann and Hugo Weaving.
  Fact 0.11: Chan obtained a Bachelor of Dramatic Arts in Acting at NIDA.
  Fact 0.12: Chan is the co-founder of the production company 'BananaMana Films'.
  Fact 0.13: Chan co-founded BananaMana Films along with Christian Lee.
  Fact 0.14: Chan currently resides in Singapore.
Sentence 1: Pocahontas is a 1995 American animated musical romantic drama film produced by Walt Disney Feature Animation for Walt Disney Pictures, the 33rd Disney animated feature film. Directed by Mike Gabriel and Eric Goldberg, the film is inspired by the Native American woman Pocahontas, and portrays a fictionalized account of her historical encounter with Englishman John Smith and the Jamestown settlers that arrived from the Virginia Company. The voice cast stars Irene Bedard and Mel Gibson as Pocahontas and Smith, respectively, with David Ogden Stiers, Russell Means, Christian Bale, Billy Connolly, and Linda Hunt. The musical score was written by Alan Menken, with songs written by Menken and lyricist Stephen Schwartz.
  Fact 1.0: Pocahontas is a 1995 American animated musical romantic drama film.
  Fact 1.1: Pocahontas was produced by Walt Disney Feature Animation for Walt Disney Pictures.
  Fact 1.2: Pocahontas is the 33rd Disney animated feature film.
  Fact 1.3: Pocahontas was directed by Mike Gabriel and Eric Goldberg.
  Fact 1.4: Pocahontas is inspired by the Native American woman Pocahontas.
  Fact 1.5: Pocahontas portrays a fictionalized account of her historical encounter with Englishman John Smith.
  Fact 1.6: Pocahontas portrays a fictionalized account of her historical encounter with the Jamestown settlers that arrived from the Virginia Company.
  Fact 1.7: Irene Bedard voices Pocahontas.
  Fact 1.8: Mel Gibson voices John Smith.
  Fact 1.9: The voice cast includes David Ogden Stiers, Russell Means, Christian Bale, Billy Connolly and Linda Hunt.
  Fact 1.10: The musical score was written by Alan Menken.
  Fact 1.11: The songs were written by Alan Menken and lyricist Stephen Schwartz.

Retrieved items:
<item 1>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' animated feature film The Lion King (1994) as the main antagonist. The character is voiced by
Jeremy Irons while his singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his
singing voice. Subsequently, Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in which he is voiced
entirely by Cummings, and has a non speaking role in The Lion King 11⁄2 as well as appearing in the Broadway musical adaptation of the film, in which the role
of Scar was originated by John Vickery.
</item 1>

<item 2>
John de Lancie
John de Lancie (born March 20, 1948) is an American actor, comedian, director, producer, writer, singer, musician, and voice artist, best known for his role as
Q in Star Trek: The Next Generation (1987 -- 94), Star Trek: Deep Space Nine (1993 -- 99), and Star Trek: Voyager (1995 -- 2001) and the voice of Discord in My
Little Pony: Friendship Is Magic (2010 -- present).
</item 2>

<item 3>
Jack Clay
A graduate of the Northwestern University school of speech under Alvina Krause, Clay taught at Oberlin College (1956 - 1957), the University of Miami (1957 -
1961), and the University of South Florida (1961 - 1966). He also headed the Professional Actors Training Programs at Southern Methodist University (1966 -
1986) and the University of Washington (1986 - 1991.) While in Dallas, He founded "Stage #1," a professional acting company, and served as its artistic director
for eight years.
</item 3>

<item 4>
Pocahontas (1995 film)
Pocahontas is a 1995 American animated musical romantic drama film produced by Walt Disney Feature Animation for Walt Disney Pictures, the 33rd Disney animated
feature film. Directed by Mike Gabriel and Eric Goldberg, the film is inspired by the Native American woman Pocahontas, and portrays a fictionalized account of
her historical encounter with Englishman John Smith and the Jamestown settlers that arrived from the Virginia Company. The voice cast stars Irene Bedard and Mel
Gibson as Pocahontas and Smith, respectively, with David Ogden Stiers, Russell Means, Christian Bale, Billy Connolly, and Linda Hunt. The musical score was
written by Alan Menken, with songs written by Menken and lyricist Stephen Schwartz.
</item 4>

<item 5>
Sterling Holloway
Sterling Price Holloway Jr. (January 4, 1905 -- November 22, 1992) was an American character actor and voice actor who appeared in over 100 films and 40
television shows. He was also a voice actor for The Walt Disney Company, well known for his distinctive tenor voice, and served as the original voice of the
title character in Walt Disney's Winnie the Pooh.
</item 5>

<item 6>
Digory Kirke
In the 2005 film The Chronicles of Narnia: The Lion, the Witch and the Wardrobe, he is played as an adult by Jim Broadbent.
</item 6>

<item 7>
Gary Oldman
He also played a lead role in Catherine Hardwicke's Red Riding Hood. Oldman voiced the role of villain Lord Shen and was nominated for an Annie Award for his
performance in Kung Fu Panda 2.
</item 7>

<item 8>
Christopher Knights
Christopher Knights is an English voice actor, film editor and camera operator best known for providing the voice of Private the Penguin in Madagascar. He
worked on several DreamWorks films Shrek, Shrek 2, Shrek the Third and Shrek 4 - D. He started his filming career at Amblimation studios and worked on We're
Back! A Dinosaur's Story and Balto. When he joined DreamWorks he not only started his editing career but also his acting career. He worked on the Shrek series
as an associate editor and voice of the Three Blind Mice and Thelonious, Lord Farquad's Henchman. He worked many times with another English cameraman and voice
actor, Simon J. Smith.
</item 8>

<item 9>
Patrick Stewart
In the 1980s, Stewart began working in American television and film, with roles such as Captain Jean - Luc Picard in Star Trek: The Next Generation and its
successor films, as Professor Charles Xavier in the X-Men series of superhero movies, the lead of the Starz TV series Blunt Talk, and voice roles such as CIA
Deputy Director Avery Bullock in American Dad! and the poo emoji in The Emoji Movie. Having remained with the Royal Shakespeare Company, in 2008 Stewart played
King Claudius in Hamlet on the West End and won a second Olivier Award.
</item 9>

<item 10>
Aidan Turner
Aidan Turner (born 19 June 1983) is an Irish actor. He is best known for his roles as Kíli in the three - part fantasy film The Hobbit and Ross Poldark in the
2015 BBC adaptation of The Poldark Novels by Winston Graham. Notable television roles include those of Dante Gabriel Rossetti in Desperate Romantics, Ruairí
McGowan in The Clinic, and John Mitchell in the supernatural drama series Being Human.
</item 10>

<item 11>
Pocahontas (1995 film)
Mel Gibson as John Smith, the love interest of Pocahontas. He is the only settler in Jamestown willing to befriend the natives due to his love for Pocahontas
and acceptance of other cultures. John Pomeroy served as the supervising animator for John Smith.
</item 11>

<item 12>
John Kassir
He is also known for his various roles in season 1 of The Amanda Show. He voiced the Ice King in the original Adventure Time pilot but was replaced by Tom Kenny
for the series. He also provided additional voice over work for Sonic the Hedgehog, Eek! The Cat, The Brothers Flub, Dead Rising, Casper's Scare School, Spider
- Man 3, Curious George 2: Follow That Monkey!, Diablo III, Monsters University, The Prophet, Halo 5: Guardians and The Secret Life of Pets.
</item 12>

<item 13>
Will Smith
Smith was born on September 25, 1968 in Philadelphia, Pennsylvania, to Caroline (Bright), a Philadelphia school board administrator, and Willard Carroll Smith
Sr., a U.S. Air Force veteran and refrigeration engineer. He grew up in West Philadelphia's Wynnefield neighborhood, and was raised Baptist. He has an elder
sister named Pamela and two younger siblings, twins Harry and Ellen. Smith attended Our Lady of Lourdes, a private Catholic elementary school in Philadelphia.
His parents separated when he was 13, but did not actually divorce until around 2000.Smith attended Overbrook High School. While it has been widely reported
that Smith turned down a scholarship to attend the Massachusetts Institute of Technology (MIT), he never applied to college because he "wanted to rap." Smith
says he was admitted to a "pre-engineering [summer] program" at MIT for high school students, but he did not attend. According to Smith, "My mother, who worked
for the School Board of Philadelphia, had a friend who was the admissions officer at MIT. I had pretty high SAT scores and they needed black kids, so I probably
could have gotten in. But I had no intention of going to college."
</item 13>

<item 14>
Richard Armitage (actor)
Richard Crispin Armitage (born 22 August 1971) is an English film, television, theatre and voice actor. He received notice in the UK with his first leading role
as John Thornton in the British television programme North & South (2004). But it was his role as dwarf prince and leader Thorin Oakenshield in Peter Jackson's
film trilogy adaptation of The Hobbit that first brought him international recognition. Other notable roles include John Proctor in Yaël Farber's stage
production of Arthur Miller's The Crucible, Francis Dolarhyde in the American TV series Hannibal, Lucas North in the British TV drama Spooks, John Porter in the
British TV drama Strike Back, and Guy of Gisborne in the British TV drama Robin Hood. He more recently voiced Trevor Belmont in the Netflix adaptation of
Castlevania.
</item 14>

<item 15>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' 32nd animated feature film The Lion King (1994). The character is voiced by Jeremy Irons
while his singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his singing voice.
Subsequently, Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in both of which he is voiced entirely by
Cummings, as well as appearing in the Broadway musical adaptation of the film, in which the role of Scar was originated by John Vickery.
</item 15>

<item 16>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' animated feature film The Lion King (1994). The character is voiced by Jeremy Irons while his
singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his singing voice. Subsequently,
Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in which he is voiced entirely by Cummings, and has a non
speaking role in The Lion King 11⁄2 as well as appearing in the Broadway musical adaptation of the film, in which the role of Scar was originated by John
Vickery.
</item 16>

<item 17>
John Bell (Scottish actor)
John Bell (born October 20, 1997) is a Scottish actor who played Bain in two installments of the Hobbit film series, Angus in Battleship, Helius in Wrath of the
Titans and as Toby Coleman in Tracy Beaker Returns.
</item 17>

<item 18>
Pocahontas (1995 film)
In the Powhatan tribe in Tsenacommacah, North America, Pocahontas, the daughter of Chief Powhatan, fears being possibly wed to Kocoum, a brave warrior whom she
sees as too serious for her own free - spirited personality. Powhatan gives Pocahontas her mother's necklace as a present. Pocahontas, along with her friends,
the raccoon Meeko and hummingbird Flit, visit Grandmother Willow, a spiritual talking willow tree, and speaks of a dream involving a spinning arrow, and her
confusion regarding what her path in life should be. Grandmother Willow then alerts Pocahontas to the arriving English.
</item 18>

<item 19>
John Kassir
John Kassir (born October 24, 1957) is an American actor and voice actor. He is known as the voice of the Crypt Keeper in HBO's Tales from the Crypt franchise.
Kassir is also known for his role as Ralph in the Off - Broadway show Reefer Madness, as well as its film adaptation, as well as his voice over work as Buster
Bunny (taking over for Charlie Adler late in the final season of Tiny Toon Adventures), Ray ``Raymundo ''Rocket on Rocket Power, the mischievous raccoon Meeko
in Pocahontas and its direct - to - video sequel, Jibolba in the Tak and the Power of Juju video game series, Pete Puma in The Looney Tunes Show, and Deadpool
in X-Men Legends II: Rise of Apocalypse and the Marvel: Ultimate Alliance series. He has also done the voice of Rizzo for the Spyro game, Skylanders: Spyro's
Adventure, and voiced Ghost Roaster in Skylanders: Giants, as well as Short Cut in Skylanders: Trap Team and Pit Boss in Skylanders: Imaginators.
</item 19>

<item 20>
Richmond, Virginia
From earliest days, Virginia, and Richmond in particular, have welcomed live theatrical performances. From Lewis Hallam's early productions of Shakespeare in
Williamsburg, the focus shifted to Richmond's antebellum prominence as a main colonial and early 19th century performance venue for such celebrated American and
English actors as William Macready, Edwin Forrest, and the Booth family. In the 20th century, Richmonders' love of theater continued with many amateur troupes
and regular touring professional productions. In the 1960s a small renaissance or golden age accompanied the growth of professional dinner theaters and the
fostering of theater by the Virginia Museum, reaching a peak in the 1970s with the establishment of a resident Equity company at the Virginia Museum Theater
(now the Leslie Cheek) and the birth of Theatre IV, a company that continues to this day.
</item 20>
=== END ITEM id=a1d4762bd7a88b9c ===
