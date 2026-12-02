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

=== ITEM id=7938730a6e5d5842 ===
Gold sentences and facts:
Sentence 0: More Hot Rocks (Big Hits & Fazed Cookies) is the second compilation album of Rolling Stones music released by former manager Allen Klein's ABKCO Records (who usurped control of the band's Decca/London material in 1970) after the band's departure from Decca and Klein.
  Fact 0.0: More Hot Rocks (Big Hits & Fazed Cookies) is the second compilation album of Rolling Stones music.
  Fact 0.1: More Hot Rocks was released by ABKCO Records.
  Fact 0.2: ABKCO Records is run by former manager Allen Klein.
  Fact 0.3: Allen Klein usurped control of the Rolling Stones' Decca/London material in 1970.
  Fact 0.4: More Hot Rocks was released after the Rolling Stones departed from Decca.
  Fact 0.5: More Hot Rocks was released after the Rolling Stones departed from Allen Klein.
Sentence 1: Allen Klein (December 18, 1931 July 4, 2009) was an American businessman, music publisher, writers' representative, filmmaker and record label executive, most noted for his tough persona and aggressive, innovative negotiation tactics, many of which established higher industry standards for compensating recording artists.
  Fact 1.0: Allen Klein was born December 18, 1931.
  Fact 1.1: Allen Klein died July 4, 2009.
  Fact 1.2: Allen Klein was an American businessman.
  Fact 1.3: Allen Klein was a music publisher.
  Fact 1.4: Allen Klein was a writers' representative.
  Fact 1.5: Allen Klein was a filmmaker.
  Fact 1.6: Allen Klein was a record label executive.
  Fact 1.7: Allen Klein was most noted for his tough persona.
  Fact 1.8: Allen Klein was most noted for aggressive, innovative negotiation tactics.
  Fact 1.9: Many of Allen Klein's negotiation tactics established higher industry standards for compensating recording artists.
Sentence 2:  He first scored massive monetary and contractual windfalls for Buddy Knox and Jimmy Bowen, one-hit rockabillies of the late 1950s, then parlayed his early successes into a position managing Sam Cooke, and eventually managed the Beatles and the Rolling Stones simultaneously, along with many other artists, becoming one of the most powerful individuals in the music industry during his era.
  Fact 2.0: Allen Klein first scored massive monetary windfalls for Buddy Knox.
  Fact 2.1: Allen Klein first scored massive contractual windfalls for Buddy Knox.
  Fact 2.2: Allen Klein first scored massive monetary windfalls for Jimmy Bowen.
  Fact 2.3: Allen Klein first scored massive contractual windfalls for Jimmy Bowen.
  Fact 2.4: Buddy Knox and Jimmy Bowen were one-hit rockabillies of the late 1950s.
  Fact 2.5: Allen Klein later parlayed his early successes into a position managing Sam Cooke.
  Fact 2.6: Allen Klein eventually managed the Beatles.
  Fact 2.7: Allen Klein eventually managed the Rolling Stones.
  Fact 2.8: Allen Klein managed the Beatles and the Rolling Stones simultaneously.
  Fact 2.9: Allen Klein managed many other artists.
  Fact 2.10: Allen Klein became one of the most powerful individuals in the music industry during his era.

Retrieved items:
<item 1>
George Thorogood
George Thorogood (born February 24, 1950) is an American musician, singer and songwriter from Wilmington, Delaware.

 His "high-energy boogie-blues" sound became a staple of 1980s rock radio, with hits like his original songs "Bad to the Bone" and "I Drink Alone".

 He has also helped popularize older songs by American icons, such as "Move It on Over", "Who Do You Love?

", and "House Rent Boogie/One Bourbon, One Scotch, One Beer", which became staples of classic rock radio.
</item 1>

<item 2>
Rock Star Supernova
Rock Star Supernova was a reality television-formed supergroup consisting of drummer Tommy Lee (Mötley Crüe), bassist Jason Newsted (ex-Metallica), guitarist
Gilby Clarke (ex-Guns N' Roses) and singer Lukas Rossi.

 The band was formed during the second season of the Rock Star Reality TV series which was called .
</item 2>

<item 3>
More Hot Rocks (Big Hits &amp; Fazed Cookies)
More Hot Rocks (Big Hits & Fazed Cookies) is the second compilation album of Rolling Stones music released by former manager Allen Klein's ABKCO Records (who
usurped control of the band's Decca/London material in 1970) after the band's departure from Decca and Klein.

 Released in late 1972 as the follow-up to the hugely successful "Hot Rocks 1964–1971", it was another success for Klein and ABKCO.
</item 3>

<item 4>
Hot Rocks 1964–1971
Hot Rocks 1964–1971 is the first compilation album of Rolling Stones music released by former manager Allen Klein's ABKCO Records (who gained control of the
band's Decca/London material in 1970) after the band's departure from Decca and Klein.

 Released in late 1971, it proved to be The Rolling Stones' biggest-selling release of their career and an enduring and popular retrospective.
</item 4>

<item 5>
Bigtop Records
Bigtop Records was an American record label started by music executive Johnny Bienstock and the major music publisher Hill & Range Music and was co-owned along
with Big Top Record Distributors (sic).

 Hit artists included Del Shannon, Johnny and the Hurricanes, Lou Johnson, Sammy Turner, Don and Juan, and Toni Fisher.

 Big Top Record Distributors also distributed Paul Case's Dunes Records label in the early 60's, which had hits from Ray Peterson ("Corrina, Corrina") and
Curtis Lee ("Pretty Little Angel Eyes"), both records produced by Phil Spector.

 Bell Records briefly distributed Bigtop prior to the label closing, around 1965.

 "Bigtop" also released two Mad Magazine music parody themed albums; "Mad Twists Rock 'N' Roll" and "Fink Along With Mad" in 1963.
</item 5>

<item 6>
The V.I.P.s (band)
The V.I.P.s were a British R&B musical ensemble formed in Carlisle, Cumberland, (North West England) in late 1963, out of an earlier outfit known as The
Ramrods, who had formed in Carlisle in 1960.

 After a change of personnel in April 1967, the band changed their name to "Art", and released the album "Supernatural Fairy Tales".

 They also participated to a psychedelic bizarre album called "Featuring The Human Host And The Heavy Metal Kids" by a collective known as Hapshash and the
Coloured Coat, formed by Guy Stevens and an influential British graphic design and avant-garde musical partnership between Michael English and Nigel Waymouth.

 The musicians involved in that project were Mike Harrison on keys and vocals, Luther Grosvenor on guitars, Greg Ridley on bass and Mike Kellie on drums, as
well as performances by Stevens, English and Waymouth.

 It was the first time that the term "heavy metal" was ever used in music, even though that album had nothing to do with heavy metal music, being closer to
psychedelic music.
</item 6>

<item 7>
Allen Klein
Allen Klein (December 18, 1931 July 4, 2009) was an American businessman, music publisher, writers' representative, filmmaker and record label executive, most
noted for his tough persona and aggressive, innovative negotiation tactics, many of which established higher industry standards for compensating recording
artists.

 He founded ABKCO Music & Records Incorporated.

 Klein revolutionized the income potential of recording artists, who previously had been routinely victimized by onerous record company contracts.

 He first scored massive monetary and contractual windfalls for Buddy Knox and Jimmy Bowen, one-hit rockabillies of the late 1950s, then parlayed his early
successes into a position managing Sam Cooke, and eventually managed the Beatles and the Rolling Stones simultaneously, along with many other artists, becoming
one of the most powerful individuals in the music industry during his era.
</item 7>

<item 8>
Sargent House
Sargent House is an American management company and record label based in Los Angeles.

 It was founded in June 2006 by Cathy Pellow, who is a music video commissioner for Atlantic Records and also owns a music video production company called
Refused TV.

 Pellow began managing the rock outfit RX Bandits in 2006.

 The band needed to release its new album "...And the Battle Begun", so Pellow decided to launch her own record label (also to be able to do things differently
from the traditional model of record labels).

 From that point onward, Pellow continued to manage bands and release records, all under the Sargent House banner.
</item 8>

<item 9>
Go Too
Go Too (1977) is Go's third album.

 Go was founded by Stomu Yamashta, Steve Winwood and Michael Shrieve.

 For this album, Jess Roden replaced Steve Winwood (who had left the group).

 The style of the music became modified accordingly.

 In addition, Linda Lewis was hired as a singer.

 Together with Paul Jackson, Jr. and the orchestra of Martyn Ford the album unified various soundscapes.
</item 9>

<item 10>
Souther–Hillman–Furay Band
The Souther Hillman Furay Band (SHF) was a country rock supergroup led by singer-songwriters Richie Furay (Buffalo Springfield, Poco), Chris Hillman (The Byrds,
The Flying Burrito Brothers, Manassas), and J.D. Souther (Longbranch Pennywhistle, noted songwriter for Linda Ronstadt and the Eagles).

 The band recorded two albums during the 1970s before breaking up due to disagreements between the members.
</item 10>

<item 11>
Howie Klein
Howie Klein (born 1950) is an American writer, concert promoter, disc jockey, music producer, record label founder, record label executive, progressive
political activist, and adjunct professor of music.

 He is perhaps best known for his role as President of Reprise Records from 1989 to 2001.

 He appears occasionally as himself in music-related film documentaries and has received accolades for his stance against censorship and for his advocacy of
free speech protection.
</item 11>

<item 12>
Rock &amp; Roll Over Tour
Rock and Roll Over Tour is a concert tour by the American hard rock group Kiss.

 It began November 24, 1976 (shortly after the release of the Rock and Roll Over album) and ended April 4, 1977.

 It was on this tour where the band performed for the first time at Madison Square Garden on 2/18/77 - a venue all four members of the band had long dreamed of
playing (February 18, 1977).

 The band also performed in Japan for the first time on this tour.

 They played Budokan Hall four nights in a row breaking the previous concert attendance record set by The Beatles.

 On December 12, 1976 Ace Frehley suffered a severe electrical shock on stage which delayed the concert.

 The delay lasted about fifteen minutes and then resumed; Ace was able to finish the show despite having lost feeling in one of his hands.

 Being inspired by the event, Ace wrote the song "Shock Me" which appeared on Kiss' next album release Love Gun (1977).

 It is the first Kiss song in which Ace sings lead vocals.
</item 12>

<item 13>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 13>

<item 14>
Rock Star (TV series)
Rock Star is a television series produced by Mark Burnett, David Goffin, and Lisa Hennessy in which aspiring singers from all around the world competed to
become the lead singer of a featured group.

 It debuted on CBS on July 11, 2005, to mediocre ratings.

 The show was hosted by television personality and commercial spokeswoman Brooke Burke and Jane's Addiction & Red Hot Chili Peppers lead guitarist Dave Navarro.

 In Australian band INXS chose J.D. Fortune as their new lead singer.

 For , the band Rock Star Supernova chose Lukas Rossi as the lead singer of their new supergroup.
</item 14>

<item 15>
This Mortal Coil
This Mortal Coil was a music collective led by Ivo Watts-Russell, founder of the British record label 4AD.

 Although Watts-Russell and John Fryer were technically the only two official members, the band's recorded output featured a large rotating cast of supporting
artists, many of whom were otherwise associated with 4AD, including members of Cocteau Twins, Colourbox, and Dead Can Dance.

 The project became known for its gothic, dream pop sound, and released three full albums beginning in 1984 with "It'll End in Tears".
</item 15>

<item 16>
The J. Geils Band
The J. Geils Band was an American rock band formed in 1968, in Worcester, Massachusetts, under the leadership of guitarist John "J." Geils.

 The other band members included vocalist Peter Wolf, harmonica player Richard "Magic Dick" Salwitz, drummer Stephen Bladd, vocalist/keyboardist Seth Justman
and bassist Danny Klein.

 Wolf and Justman served as principal songwriters.

 The band played R&B-influenced blues rock during the 1970s and soon achieved commercial success before moving towards a more mainstream radio-friendly sound in
the early 1980s, which brought the band to its commercial peak.

 After Wolf left the band in 1983 to pursue a solo career, the band released one more album in 1984 with Justman on lead vocals before breaking up in 1985.

 Beginning in 1999, the band had several reunions prior to the death of its namesake founder J. Geils on April 11, 2017.
</item 16>

<item 17>
Hot Streets
Hot Streets is the tenth studio album (twelfth overall) by the American band Chicago, released in 1978.

 In many ways, "Hot Streets" marked the beginning of a new era for the band, turning to disco music, a move which would be derided in retrospect.

 It was also the band's first album with all-new material released since their second that didn't have a numbered title.

 It was also the first album not to feature original guitarist/vocalist Terry Kath, who died from an accidental self-inflicted gunshot wound in January 1978.

 He was replaced by Donnie Dacus on this album.
</item 17>

<item 18>
Music West Records
Music West Records was an independent record company founded by Allan Kaplan on December 1985 in San Rafael, California.

 The company was initially formed to promote Ray Lynch.

 During its run, artists released under the record company included Jim Chappell, Kenneth Nash, Chris Spheeris, and Øystein Sevåg.

 According to Gary Chappell, the manufacturer for Music West, the artists originated independently, claiming that the company's idea "has a statement that comes
directly from the
</item 18>

<item 19>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 19>

<item 20>
George Thorogood and the Destroyers (album)
George Thorogood and the Destroyers is the self-titled debut album by American blues rock band George Thorogood and the Destroyers, released in 1977.

 Consisting mostly of covers of blues hits, it included a medley of John Lee Hooker's "House Rent Boogie" and "One Bourbon, One Scotch, One Beer", the latter a
song written by Rudy Toombs for Amos Milburn, and later covered by Hooker.
</item 20>
=== END ITEM id=7938730a6e5d5842 ===

=== ITEM id=ced5b2cd4820bcf5 ===
Gold sentences and facts:
Sentence 0: DJ Lance Rock -- ( Portrayed by Lance Robertson U.S. , voice dubbed by Ortis Deley in the UK ) A DJ who is the narrator and friend of the other characters and the series ' host . Muno -- ( Voiced by Adam Deibert U.S. , Bob Golding UK ) A friendly red cyclops boy . He 's the tallest , is somewhat clumsy and has a close bond with Foofa ( though she also bonds with Brobee in the same way ) . He is also the band 's guitarist . In the episodes `` Family '' , `` Circus '' , and `` Baby '' , his family makes an appearance . During Super Bowl XLIV , he appeared in a commercial for the Kia Sorento . His realm resembles the moon , another planet , or a desert and he has a pet horse . He has three stomachs as seen in the X-ray in the Season 1 episode `` Halloween '' ( # 13 ) . However another X-ray in the Season 1 episode `` Imagine '' ( # 20 ) shows him with one stomach , a normal heart and lungs . His catchphrase is `` Razzle Dazzle '' . Foofa -- ( Voiced by Emma Jacobs - Briggs U.S. , Teresa Gallagher UK ) A female flower bubble character who 's `` pink and happy . '' She likes flowers , rainbows and unicorns . Her instrument is the tambourine . Her realm is a spring or summer meadow . Brobee -- ( Voiced by Amos Watene U.S. , Simon Feilder UK ) A small , green monster boy and the baby of the gabbas . He is the drummer for the Gabba band . He is the one of the characters whose facial expression changes depending on the situation ; his normal face turning into a frown , and vice versa . He is often subjected to trying new foods . His realm is a vast autumn forest . It is mentioned that he is four years old . Toodee -- ( Voiced by Erin Pearce U.S. , Jonell Elliot UK ) A blue arctic female cat - dragon who loves to have fun . She has a close bond with Plex and is the bassist for the Gabba band . She resides in a winter arctic realm , with icicles . Plex -- ( Voiced by Christian Jacobs U.S. , Simon Feilder UK ) A magic yellow robot boy and the oldest of the gabbas and he is Toodee 's love instest . He is portrayed as being smart and as the leader of Gabba Land . Plex usually teaches lessons to his friends and is a father figure to the gang . He can also use his special ray to bring things into existence . His instrument is the keytar . He has no realm in particular , though he seems to have a `` docking station '' between Foofa and Brobee 's realms . In `` Gabbaland Begins '' , Plex is the last in DJ Lance 's original creations after he goes through Muno , Foofa , Brobee , and Toodee , although , Brobee is supposedly a four - year - old in the series . Gooble - ( Voiced by Joel Fox U.S. ) A ghost who is always so sad and crying . He resides in a haunted house located in a non-gabba land - place named `` Gooble Land '' .
  Fact 0.0: DJ Lance Rock is portrayed by Lance Robertson in the U.S.
  Fact 0.1: DJ Lance Rock's voice is dubbed by Ortis Deley in the UK.
  Fact 0.2: DJ Lance Rock is a DJ.
  Fact 0.3: DJ Lance Rock is the narrator of the series.
  Fact 0.4: DJ Lance Rock is a friend of the other characters.
  Fact 0.5: DJ Lance Rock is the host of the series.
  Fact 0.6: Muno is voiced by Adam Deibert in the U.S.
  Fact 0.7: Muno is voiced by Bob Golding in the UK.
  Fact 0.8: Muno is a friendly red cyclops boy.
  Fact 0.9: Muno is the tallest.
  Fact 0.10: Muno is somewhat clumsy.
  Fact 0.11: Muno has a close bond with Foofa.
  Fact 0.12: Foofa also bonds with Brobee in the same way.
  Fact 0.13: Muno is also the band's guitarist.
  Fact 0.14: Muno's family makes an appearance in the episodes 'Family', 'Circus', and 'Baby'.
  Fact 0.15: Muno appeared in a commercial for the Kia Sorento during Super Bowl XLIV.
  Fact 0.16: Muno's realm resembles the moon, another planet, or a desert.
  Fact 0.17: Muno has a pet horse.
  Fact 0.18: Muno has three stomachs as seen in the X-ray in the Season 1 episode 'Halloween' (#13).
  Fact 0.19: Another X-ray in the Season 1 episode 'Imagine' (#20) shows Muno with one stomach.
  Fact 0.20: Another X-ray in the Season 1 episode 'Imagine' (#20) shows Muno with a normal heart.
  Fact 0.21: Another X-ray in the Season 1 episode 'Imagine' (#20) shows Muno with normal lungs.
  Fact 0.22: Muno's catchphrase is 'Razzle Dazzle'.
  Fact 0.23: Foofa is voiced by Emma Jacobs-Briggs in the U.S.
  Fact 0.24: Foofa is voiced by Teresa Gallagher in the UK.
  Fact 0.25: Foofa is a female flower bubble character.
  Fact 0.26: Foofa is pink and happy.
  Fact 0.27: Foofa likes flowers, rainbows and unicorns.
  Fact 0.28: Foofa's instrument is the tambourine.
  Fact 0.29: Foofa's realm is a spring or summer meadow.
  Fact 0.30: Brobee is voiced by Amos Watene in the U.S.
  Fact 0.31: Brobee is voiced by Simon Feilder in the UK.
  Fact 0.32: Brobee is a small, green monster boy.
  Fact 0.33: Brobee is the baby of the gabbas.
  Fact 0.34: Brobee is the drummer for the Gabba band.
  Fact 0.35: Brobee is one of the characters whose facial expression changes depending on the situation.
  Fact 0.36: Brobee's normal face turns into a frown, and vice versa.
  Fact 0.37: Brobee is often subjected to trying new foods.
  Fact 0.38: Brobee's realm is a vast autumn forest.
  Fact 0.39: It is mentioned that Brobee is four years old.
  Fact 0.40: Toodee is voiced by Erin Pearce in the U.S.
  Fact 0.41: Toodee is voiced by Jonell Elliot in the UK.
  Fact 0.42: Toodee is a blue arctic female cat-dragon.
  Fact 0.43: Toodee loves to have fun.
  Fact 0.44: Toodee has a close bond with Plex.
  Fact 0.45: Toodee is the bassist for the Gabba band.
  Fact 0.46: Toodee resides in a winter arctic realm with icicles.
  Fact 0.47: Plex is voiced by Christian Jacobs in the U.S.
  Fact 0.48: Plex is voiced by Simon Feilder in the UK.
  Fact 0.49: Plex is a magic yellow robot boy.
  Fact 0.50: Plex is the oldest of the gabbas.
  Fact 0.51: Plex is Toodee's love interest.
  Fact 0.52: Plex is portrayed as smart.
  Fact 0.53: Plex is portrayed as the leader of Gabba Land.
  Fact 0.54: Plex usually teaches lessons to his friends.
  Fact 0.55: Plex is a father figure to the gang.
  Fact 0.56: Plex can use his special ray to bring things into existence.
  Fact 0.57: Plex's instrument is the keytar.
  Fact 0.58: Plex has no realm in particular.
  Fact 0.59: Plex seems to have a 'docking station' between Foofa's and Brobee's realms.
  Fact 0.60: In 'Gabbaland Begins', Plex is the last of DJ Lance's original creations.
  Fact 0.61: In 'Gabbaland Begins', Plex comes after Muno, Foofa, Brobee, and Toodee in DJ Lance's original creations.
  Fact 0.62: Brobee is supposedly a four-year-old in the series.
  Fact 0.63: Gooble is voiced by Joel Fox in the U.S.
  Fact 0.64: Gooble is a ghost.
  Fact 0.65: Gooble is always so sad and crying.
  Fact 0.66: Gooble resides in a haunted house.
  Fact 0.67: The haunted house is located in a non-Gabba land place named 'Gooble Land'.
Sentence 1: Hosted by a character named DJ Lance Rock , the series featured a mix of live - action segments featuring cartoonish costumed characters -- Muno ( the red cyclops ) , Foofa ( the pink flower bubble ) , Brobee ( a little hairy green monster ) , Toodee ( the blue cat - dragon ) and Plex ( the magic yellow robot ) -- and many short animated sketches and musical numbers .
  Fact 1.0: The series was hosted by a character named DJ Lance Rock.
  Fact 1.1: The series featured a mix of live-action segments.
  Fact 1.2: The live-action segments featured cartoonish costumed characters.
  Fact 1.3: The series featured many short animated sketches.
  Fact 1.4: The series featured many musical numbers.
  Fact 1.5: Muno is the red cyclops.
  Fact 1.6: Foofa is the pink flower bubble.
  Fact 1.7: Brobee is a little hairy green monster.
  Fact 1.8: Toodee is the blue cat-dragon.
  Fact 1.9: Plex is the magic yellow robot.

Retrieved items:
<item 1>
Yo Gabba Gabba!
Music is ... Awesome ! ( 2009 ) Music is ... Awesome ! Volume 2 ( 2010 ) Music is ... Awesome ! Volume 3 ( 2011 ) Music is ... Awesome ! Volume 4 ( 2012 ) Hey !
( 2017 ) Fantastic Voyages ( 2017 ) ABC for Kids released a CD in 2010 titled Yo Gabba Gabba ! Party In My Tummy . Stage shows ( edit ) The world premiere live
concert tour of Yo Gabba Gabba ! took place in Australia in May 2009 . DJ Lance Rock , Muno , Foofa , Brobee , Toodee and Plex performed in Wollongong ,
Melbourne , Brisbane and Sydney with an indie house - band and secret special guests at each show . Additional tours in the United States and other countries
have been performed throughout 2013 . Shows have been toured including three presented by Kia Motors and a special Christmas one presented by Citi , Just Dance
Kids & Toys for Tots . `` Yo Gabba Gabba ! LIVE ! : There 's a Party in My City ! ''
</item 1>

<item 2>
Yo Gabba Gabba!
Yo Gabba Gabba ! - Wikipedia Yo Gabba Gabba ! Jump to : navigation , search Yo Gabba Gabba ! Yo Gabba Gabba ! title card Genre Educational Created by Christian
Jacobs Scott Schultz Developed by Kay Wilson Stallings Directed by Christian Jacobs Scott Schultz Matt Fackrell Matt Chapman Presented by Lance Robertson Voices
of Adam Delbert Christian Jacobs Amos `` Mossi '' Watene Erin Pearce Emma Jacobs - Briggs Country of origin United States Original language ( s ) English No. of
seasons No. of episodes 66 ( list of episodes ) Production Executive producer ( s ) Michael Polis Jon Berrett Producer ( s ) Justin Lyon Ritamarie Peruggi
Running time 25 minutes Production company ( s ) The Magic Store W ! ldbrain Entertainment Nickelodeon Productions Distributor DHX Media Release Original
network Nickelodeon Nick Jr . Original release August 20 , 2007 ( 2007 - 08 - 20 ) -- November 12 , 2015 ( 2015 - 11 - 12 ) External links Website Yo Gabba
Gabba !
</item 2>

<item 3>
Yo Gabba Gabba!
He is the drummer for the Gabba band . He is the one of the characters whose facial expression changes depending on the situation ; his normal face turning into
a frown , and vice versa . He is often subjected to trying new foods . His realm is a vast autumn forest . It is mentioned that he is four years old . Toodee --
( Voiced by Erin Pearce U.S. , Jonell Elliot UK ) A blue arctic female cat - dragon who loves to have fun . She has a close bond with Plex and is the bassist
for the Gabba band . She resides in a winter arctic realm , with icicles . Plex -- ( Voiced by Christian Jacobs U.S. , Simon Feilder UK ) A magic yellow robot
boy and the oldest of the gabbas and he is Toodee 's love instest . He is portrayed as being smart and as the leader of Gabba Land . Plex usually teaches
lessons to his friends and is a father figure to the gang . He can also use his special ray to bring things into existence . His instrument is the keytar .
</item 3>

<item 4>
Yo Gabba Gabba!
LIVE ! : There 's a Party in My City ! '' ( 2010 - 2011 ) `` Yo Gabba Gabba ! LIVE ! 2 : It 's Time to Dance ! '' ( 2011 ) `` Yo Gabba Gabba ! LIVE ! 3 : Get
the Sillies Out ! '' ( 2012 ) `` Yo Gabba Gabba ! LIVE ! 4 : A Very Awesome YGG Holiday Show ! '' ( 2014 ) `` Yo Gabba Gabba ! LIVE ! 5 : Music Is Awesome '' (
2015 ) Nick Jr . Australia released a tour in 2009 called Yo Gabba Gabba : LIVE on Stage ! Mobile streaming ( edit ) On March 8 , 2017 , the first season ( 20
episodes ) of the show were made available for streaming on the Noggin video subscription service . The remaining three seasons ( 46 episodes ) will be launched
soon . Critical reception ( edit ) On April 30 , 2008 the television show received a Daytime Emmy nomination for Outstanding Achievement in Costume Design /
Styling .
</item 4>

<item 5>
Yo Gabba Gabba!
is an American live action / puppet educational children 's television show starring five costumed toys come to life and their friend DJ Lance Rock . The series
premiered on Nick Jr . August 20 , 2007 and ended on November 12 , 2015 . There is a single topic in each episode , e.g. `` Adventure '' , `` Friends '' , and
`` Dance '' , through songs and short storylines in the half - hour program . Additionally , the show teaches children life and social skills , such as sharing
and trying new foods . It also encourages viewers to move along with and dance with the characters in the program . The show is noted for its indie - culture
guest stars and bands , and for drawing visual inspiration from 8 - bit video games and H.R. Pufnstuf , among other television shows . Created by Christian
Jacobs ( lead singer of the Aquabats ) and Scott Schultz , the show is written to appeal to children and their parents . The television program has spawned a
touring live stage show , various toys and branded clothing . Trademarks relating to Yo Gabba Gabba !
</item 5>

<item 6>
Yo Gabba Gabba!
Yo Gabba Gabba ! won for the year 2009 and 2010 . In February 2013 , Yo Gabba Gabba ! won two Kidscreen Awards for `` Best Non-Animated or Mixed Series 2013 ''
and `` Best Music 2013 '' In other Media ( edit ) In 2009 , the cast was featured in their own float in the Macy 's Thanksgiving Day Parade . Muno was featured
in a commercial for the Kia Sorento that aired during the 2010 Super Bowl and a subsequent Kia commercials in 2011 , also the character Brobee appeared in a
2011 advertisement for Wonderful Pistachios . The cast appeared in the Big Time Rush episodes `` Big Time Audition '' , `` Big Time Halloween '' and `` Big Time
Cameos . '' Yo Gabba Gabba ! appeared in True Jackson VP in the episode `` Trapped in Paris . '' Garry Lyon , of The Footy Show , an Australian Football League
panel show , performed an interpretive cycle ( Yo Gabba Gazza ! ) based on the Yo Gabba Gabba ! dancing style after losing a humorous bet .
</item 6>

<item 7>
Yo Gabba Gabba!
Trademarks relating to Yo Gabba Gabba ! and its characters are held by GabbaCaDabra , LLC. in partnership with The Magic Store and WildBrain . Contents ( hide )
1 Overview 2 History 3 Production 4 Episode structure 5 The Stars 6 Regular segments 7 Episodes 8 Video releases 9 Soundtrack releases 10 Stage shows 11 Mobile
streaming 12 Critical reception 13 In other media 14 References 15 External links Overview ( edit ) Hosted by a character named DJ Lance Rock , the series
featured a mix of live - action segments featuring cartoonish costumed characters -- Muno ( the red cyclops ) , Foofa ( the pink flower bubble ) , Brobee ( a
little hairy green monster ) , Toodee ( the blue cat - dragon ) and Plex ( the magic yellow robot ) -- and many short animated sketches and musical numbers .
</item 7>

<item 8>
Yo Gabba Gabba!
Other small segments include `` Mark 's Magic Pictures '' and `` Biz 's Beat of the Day '' . Near the end of each episode , DJ Lance and the gabbas do a mix -
like song about what had occurred during the main segments . After it is finished , DJ Lance shouts `` YOOOO Gabba Gabba ! '' once again , and then Brobee ,
Muno , Toodee , Foofa , and Plex turn back into toys . One - by - one , DJ Lance puts them back in the radio , closes the radio , and then walks off carrying it
. The credits then roll . The stars ( edit ) DJ Lance Rock -- ( Portrayed by Lance Robertson U.S. , voice dubbed by Ortis Deley in the UK ) A DJ who is the
narrator and friend of the other characters and the series ' host . Muno -- ( Voiced by Adam Deibert U.S. , Bob Golding UK ) A friendly red cyclops boy . He 's
the tallest , is somewhat clumsy and has a close bond with Foofa ( though she also bonds with Brobee in the same way ) .
</item 8>

<item 9>
Yo Gabba Gabba!
Episode structure ( edit ) All episodes follow a similar format . In the opening scene , DJ Lance Rock is shown walking on a plain white background while
holding a gray radio with colorful buttons . He then gets to a table scenery that involves four different colored lands and a gray cloth underneath it . He then
places down the radio , and then he shouts `` YOOOO Gabba Gabba ! '' and opens the radio , and inside it are 5 toy figures : Toodee , Muno , Foofa , Plex , and
Brobee . He places down the figures one - by - one , and then they become alive . The episode features four main segments ( it was shortened to three after the
first season ) that are connected to each other as a plot . They involve DJ Lance and the gabbas doing an activity . After each main segment , a short clip is
shown that shows a kid dancing around . The kid says his or her name , followed by `` I like to dance ! '' . Between the main segments , there is another
segment called `` The Super Music Friends Show '' , which features a performance by a band about the episode 's topic .
</item 9>

<item 10>
Yo Gabba Gabba!
The toy models of the characters that appeared at the beginning and end of each show were made by Kidrobot . History ( edit ) Yo Gabba Gabba ! was developed by
two Southern California fathers , Christian Jacobs and Scott Schultz , who first started working together as teenagers , producing and directing skateboarding
videos . Their goal was to design a kids ' show that was entertaining while featuring real artists and real performers . Both had no previous experience writing
for television , let alone children 's broadcasting or education . In developing the show they took inspiration from a number of sources including Sesame Street
, The Electric Company , Pee - wee 's Playhouse , as well as Sid and Marty Krofft puppet shows Banana Splits and H.R. Pufnstuf . In 1999 , after becoming
parents , Jacobs and Schultz started playing around with ideas for children 's television and produced a pilot independently financed by small loans from
friends and family . Yo Gabba Gabba ! did not get much attention until it started circulating on the Internet .
</item 10>
=== END ITEM id=ced5b2cd4820bcf5 ===

=== ITEM id=df85af9444f1f895 ===
Gold sentences and facts:
Sentence 0:  The first of the books was optioned by Universal Pictures after a bidding war over the manuscript.
  Fact 0.0: The first of the books was optioned by Universal Pictures.
  Fact 0.1: The option followed a bidding war over the manuscript.
Sentence 1:  The company was founded in 1912 by Carl Laemmle, Mark Dintenfass, Charles O. Baumann, Adam Kessel, Pat Powers, William Swanson, David Horsley, Robert H. Cochrane, and Jules Brulatour, and is the oldest surviving film studio in the United States, the world's fourth oldest after Gaumont, Pathé and Nordisk Film, and the oldest in terms of the overall film market .
  Fact 1.0: The company was founded in 1912.
  Fact 1.1: The company was founded by Carl Laemmle, Mark Dintenfass, Charles O. Baumann, Adam Kessel, Pat Powers, William Swanson, David Horsley, Robert H. Cochrane, and Jules Brulatour.
  Fact 1.2: The company is the oldest surviving film studio in the United States.
  Fact 1.3: The company is the world's fourth oldest film studio, after Gaumont, Pathé and Nordisk Film.
  Fact 1.4: The company is the oldest film studio in terms of the overall film market.

Retrieved items:
<item 1>
Field Enterprises
Field Enterprises was a private holding company founded on August 31, 1944, by Marshall Field III and others whose main asset was the "Chicago Sun".

 That same year the company acquired the book publishers Simon & Schuster and Pocket Books.
</item 1>

<item 2>
Geoffrey Rush
Geoffrey Roy Rush {'1': ", '2': ", '3': ", '4': "} (born 6 July 1951) is an Australian actor and film producer.

 Rush is the youngest amongst the few people who have won the "Triple Crown of Acting": the Academy Award, the Primetime Emmy Award, and the Tony Award.

 He has won one Academy Award for acting (from four nominations), three British Academy Film Awards (from five nominations), two Golden Globe Awards and four
Screen Actors Guild Awards. Rush is the founding President of the Australian Academy of Cinema and Television Arts and was named the 2012 Australian of the
Year.

 He is also the first actor to win the Academy Award, BAFTA Award, Critics' Choice Movie Award, Golden Globe Award, and Screen Actors Guild Award for a single
performance in film for his performance in "Shine" (1996).
</item 2>

<item 3>
Joshua Bloom
Joshua Simon Bloom (born June 8, 1974 in Washington, D.C.) is an American astrophysicist, full professor of astronomy at the University of California, Berkeley,
and was the CTO and co-founder of the machine-learning company wise.io (acquired by General Electric, 2016).

 He received a Bachelor of Arts in astronomy and astrophysics and physics from the Harvard College in 1996, an M.Phil from Cambridge University in 1997, and a
PhD in astronomy from the California Institute of Technology in 2002.

 He was a Junior Fellow of the Harvard Society of Fellows from 2002 to 2005.

 His astronomy research focuses on gamma-ray bursts and other astrophysical transients such as supernovae and tidal disruption events.

 He is author of the book "What Are Gamma-Ray Bursts?"

 published by Princeton University Press in 2011.
</item 3>

<item 4>
John Dunning (film producer)
John Dunning (April 27, 1927–September 19, 2011) was a pioneering Canadian film producer from Montreal who co-founded the Canadian film production company
Cinépix and produced early works by notable Canadian directors David Cronenberg and Ivan Reitman.

 Dunning launched Cinépix with partner André Link in Montreal in the early 1960s.

 Their biggest commercial success—and the first Canadian box office hit—came with Reitman’s "Meatballs" (1979).
</item 4>

<item 5>
Bogle-L'Ouverture Publications
Bogle-L’Ouverture Publications (BLP) is a radical London-based publishing company founded in 1968 by Guyanese activists Jessica Huntley (23 February 1927 – 13
October 2013) and Eric Huntley (born 25 September 1929).

 Named in honour of two outstanding liberation fighters in Caribbean history, Toussaint L'Ouverture and Paul Bogle, the company began operating during a period
in the UK when "books by Black authors or written with a sympathetic view of Black people’s history and culture were rare in mainstream bookshops in the UK."

 Alongside New Beacon Books (founded in 1966) and Allison & Busby (founded in 1967), BLP was one of the first black-owned independent publishing companies in
the UK.

 BLP has been described as "a small, unorthodox, self-financing venture that brought a radical perspective to non-fiction, fiction, poetry and children's
books."
</item 5>

<item 6>
Two Rivers Press
Two Rivers Press is an independent publishing house, based in the English town of Reading.

 Two Rivers Press was founded in 1994 by Peter Hay (1951–2003), a local artist.

 Its name reflects his enthusiasm for the town and its two rivers, the Kennet and the Thames, and its intention to explore "the place where art and history
meet".

 The name also gives a clue to the origins of the company in the, ultimately successful, opposition to Reading's proposed "Cross-Town Route", a road scheme that
would have seriously impacted the point at which the two rivers meet.
</item 6>

<item 7>
Graph query row:
organization: Universal Pictures
founded_on: 1912
person: None
connection: None
</item 7>

<item 8>
Some Kind of Fairy Tale
Some Kind of Fairy Tale is a 2012 novel by the British author Graham Joyce.

 A work of speculative fiction, it won the British Fantasy Society's Fantasy Novel of the Year award (the Robert Holdstock Award) in 2013.

 Film rights to the novel have been sold and a potential movie is in the development stage.
</item 8>

<item 9>
Mimeo, Inc
Mimeo.com, Inc. is a privately held Print on demand and digital distribution document company.

 It was the first to offer online printing and overnight delivery of complex documents and marketing materials.

 The company refers to itself as a technology company that prints.

 Customers utilize a proprietary online workflow connected to multiple print production, warehouse and distribution centers.

 Customers include small, mid-sized and large companies.

 The company was named after the Mimeograph.

 Printing and distribution centers are located in Memphis, Tennessee, Newark, New Jersey and Huntingdon, Cambridgeshire, England.
</item 9>

<item 10>
Applewood Books
Applewood Books is a book publishing company founded by Phil Zuckerman in 1976.

 They specialize in publishing exacting recreations of historic books, including complex reprints of children's art and pop-up books and other books published
by methods which duplicate antique publishing techniques.

 They have more than 2000 titles in print.

 In recent years, the company has been working to increase the number of reprints it publishes.

 In 2007, the company published over 300 titles.
</item 10>

<item 11>
Scott Free Productions
Scott Free Productions is a British film and television production company founded by filmmakers and brothers Ridley Scott and Tony Scott.

 They formed the feature film development company Percy Main Productions in 1980, naming the company after the English village Percy Main, where their father
grew up.

 The company was renamed to Scott Free Productions in 1995.

 Scott Free has produced films ranging from the 2000 Hollywood blockbuster "Gladiator" (2000) to "smaller pictures" like "Cracks" (2009).

 Between productions of "White Squall" (1996) and "G.I. Jane" (1997), Ridley Scott reorganized the company.
</item 11>

<item 12>
Damien Broderick
Damien Francis Broderick (born 22 April 1944) is an Australian science fiction and popular science writer and editor of some 70 books.

 His science fiction novel "The Dreaming Dragons" (1980) introduced the trope of the generation time machine, his "The Judas Mandala" (1982) contains the first
appearance of the term "virtual reality," and his 1997 popular science book The Spike was the first to investigate the technological Singularity in detail.
</item 12>

<item 13>
Simon Bent
Simon Bent is a British screenwriter and playwright, notable for work including BBC TV drama "" (2006), the screenplay for the feature film "Christie Malry's
Own Double-Entry" (2000), and the Joe Orton biographical play "Prick Up Your Ears" based on John Lahr's book.
</item 13>

<item 14>
Simon Bloom
Simon Bloom is a series of young adult novels by Michael Reisman.

 Set in the fictional town of Lawnville, New Jersey, it is about a boy who finds a book that lets him control the laws of physics.

 The first of the books was optioned by Universal Pictures after a bidding war over the manuscript.
</item 14>

<item 15>
Sounds True
Sounds True is a multimedia publishing company founded in 1985 by Tami Simon, with the mission of disseminating spiritual wisdom.

 The company is based in Louisville, Colorado, near Boulder, Colorado.

 The company publishes over 800 spoken-word audio and music recordings, books, multimedia learning resources, and online educational programs from those
prominent in the fields of spirituality, psychology, health, and healing, including NY-Times bestselling authors Eckhart Tolle, Pema Chodron, Geneen Roth, Jon
Kabat-Zinn, Clarissa Pinkola Estés, Andrew Weil, Brené Brown, and Caroline Myss.

 The company organizes and hosts an annual event, dedicated to personal growth and spiritual transformation, called The Wake Up Festival, in August of each
year, in Estes Park, Colorado.
</item 15>

<item 16>
Bumble and bumble
Bumble and bumble Products, LLC is one of 27 brands owned by Estée Lauder Companies, Inc.

 It was founded as a New York City hair salon in 1977 by hairdresser and entrepreneur Michael Gordon.

 The company operates two flagship salons in Manhattan: a midtown location on East 56th Street and on the top two floors of The House of Bumble in the
Meatpacking District.
</item 16>

<item 17>
Simon &amp; Schuster
Simon & Schuster, Inc. ( ), a subsidiary of CBS Corporation, is an American publishing company founded in New York City in 1924 by Richard Simon and Max
Schuster.

 As of 2016, Simon & Schuster publishes 2,000 titles annually under 35 different imprints.
</item 17>

<item 18>
Villard (imprint)
Villard, also known as Villard Books, is a publishing imprint of Random House, one of the largest publishing companies in the world.

 It was founded in 1983.

 Villard began as an independent imprint of Random House and is currently a sub-imprint of Ballantine Books, itself an imprint of Random House.

 It was named after a Stanford White brownstone mansion on Madison Avenue that was the home of Random House for twenty years.
</item 18>

<item 19>
Blitz Kids
These included Stephen Jones, Fiona Dealey, Kim Bowen, Melissa Caplan, Stephen Linard, Chris Sullivan, Judith Frankland, David Holah, Stevie Stewart, John
Galliano, Darla Jane Gilroy, Dinny Hall, Iain Webb, Simon Withers, Willy Brown, Richard Ostell, Rachel Auburn and more.

 The Blitz began making headlines thanks to its outrageous styles of clothes and make-up for both sexes, subsequently documented by Gary Kemp in his 2009
first-person book, "I Know This Much".
</item 19>

<item 20>
Francis Tresham (game designer)
Francis Tresham is a United Kingdom-based board game designer who has been producing board games since the early 1970s.

 Tresham founded and ran games company Hartland Trefoil (founded 1971), a company well known for its "Civilization" board game, until its sale to MicroProse in
1997.

 His "1829" game was the first of the "18xx" board game series and some of his board games have inspired Sid Meier computer games such as "Railroad Tycoon".
</item 20>
=== END ITEM id=df85af9444f1f895 ===

=== ITEM id=6d4336ebc95e7aee ===
Gold sentences and facts:
Sentence 0: The Partridge Family Genre Musical sitcom Created by Bernard Slade Starring Shirley Jones David Cassidy Danny Bonaduce Susan Dey Suzanne Crough Jeremy Gelbwaks Dave Madden Brian Forster Theme music composer Diane Hilderbrand Danny Janssen Wes Farrell Opening theme `` When We 're Singin ' '' ( 1970 -- 71 ) `` C'mon , Get Happy '' ( 1971 -- 74 ) Composer ( s ) George Duning Benny Golson Warren Barker Hugo Montenegro Shorty Rogers Country of origin United States Original language ( s ) English No. of seasons No. of episodes 96 ( list of episodes ) Production Executive producer ( s ) Bob Claver Producer ( s ) William Bickley Paul Junger Witt Dale McRaven Larry Rosen Mel Swope Cinematography Fred Jackman , Jr . Irving Lippman Camera setup Single - camera Running time 25 minutes Production company ( s ) Screen Gems Television ( 1970 -- 1974 ) Distributor Columbia Pictures Television ( 1974 -- 84 ; 1989 -- 96 ) DFS Program Exchange ( 1984 -- 87 ) The Program Exchange ( 1987 -- 89 ) Columbia TriStar Television ( 1996 -- 2002 ) Sony Pictures Television ( 2002 -- present ) Release Original network ABC Audio format Monaural Original release September 25 , 1970 ( 1970 - 09 - 25 ) -- March 23 , 1974 ( 1974 - 03 - 23 ) Chronology Related shows Getting Together Goober and the Ghost Chasers Partridge Family 2200 A.D.
  Fact 0.0: The Partridge Family is a musical sitcom
  Fact 0.1: The Partridge Family was created by Bernard Slade
  Fact 0.2: The Partridge Family starred Shirley Jones
  Fact 0.3: The Partridge Family starred David Cassidy
  Fact 0.4: The Partridge Family starred Danny Bonaduce
  Fact 0.5: The Partridge Family starred Susan Dey
  Fact 0.6: The Partridge Family starred Suzanne Crough
  Fact 0.7: The Partridge Family starred Jeremy Gelbwaks
  Fact 0.8: The Partridge Family starred Dave Madden
  Fact 0.9: The Partridge Family starred Brian Forster
  Fact 0.10: The Partridge Family's theme music composers were Diane Hilderbrand, Danny Janssen and Wes Farrell
  Fact 0.11: The Partridge Family's opening theme was 'When We're Singin'' (1970-71)
  Fact 0.12: The Partridge Family's opening theme was 'C'mon, Get Happy' (1971-74)
  Fact 0.13: The Partridge Family's composers were George Duning, Benny Golson, Warren Barker, Hugo Montenegro and Shorty Rogers
  Fact 0.14: The Partridge Family is from the United States
  Fact 0.15: The Partridge Family's original language is English
  Fact 0.16: The Partridge Family has 96 episodes
  Fact 0.17: The Partridge Family's executive producer was Bob Claver
  Fact 0.18: The Partridge Family's producers were William Bickley, Paul Junger Witt, Dale McRaven, Larry Rosen and Mel Swope
  Fact 0.19: The Partridge Family's cinematography was by Fred Jackman, Jr. and Irving Lippman
  Fact 0.20: The Partridge Family uses a single-camera setup
  Fact 0.21: The Partridge Family has a running time of 25 minutes
  Fact 0.22: The Partridge Family was produced by Screen Gems Television (1970-1974)
  Fact 0.23: The Partridge Family was distributed by Columbia Pictures Television (1974-84; 1989-96)
  Fact 0.24: The Partridge Family was distributed by DFS Program Exchange (1984-87)
  Fact 0.25: The Partridge Family was distributed by The Program Exchange (1987-89)
  Fact 0.26: The Partridge Family was distributed by Columbia TriStar Television (1996-2002)
  Fact 0.27: The Partridge Family was distributed by Sony Pictures Television (2002-present)
  Fact 0.28: The Partridge Family aired originally on ABC
  Fact 0.29: The Partridge Family has a monaural audio format
  Fact 0.30: The Partridge Family originally aired from September 25, 1970 to March 23, 1974
  Fact 0.31: Related shows include Getting Together
  Fact 0.32: Related shows include Goober and the Ghost Chasers
  Fact 0.33: Related shows include Partridge Family 2200 A.D.

Retrieved items:
<item 1>
The Partridge Family
1 hit ( after The Chipmunks and The Archies ) . The song 's companion LP , The Partridge Family Album , reached Number 4 in the Billboard 200 . It was also
awarded a gold disc by the RIAA in December 1970 , having sold over 500,000 copies . A string of hit Partridge singles followed : `` Does n't Somebody Want to
Be Wanted '' , `` I 'll Meet You Halfway '' , `` I Woke Up In Love This Morning '' , `` It 's One of Those Nights ( Yes Love ) '' , `` Am I Losing You '' , ``
Looking Through the Eyes of Love '' , `` Breaking Up Is Hard to Do '' , and `` A Friend and a Lover '' . These singles were showcased on million - selling
albums including Up To Date , Sound Magazine , Shopping Bag , Notebook , Crossword Puzzle , and Bulletin Board . Their holiday album A Partridge Family
Christmas Card was the No. 1 selling Christmas record of 1971 .
</item 1>

<item 2>
The Partridge Family
Tatum claimed that she had submitted a similar premise to Screen Gems prior to 1970 called Baker 's Half - Dozen . The matter was resolved out of court , with
Tatum receiving a reported $150,000 from Screen Gems . The Partridge Family , season 1 Cast and characters ( edit ) Shirley Jones as Shirley Partridge : vocals
, keyboard , tambourine , percussion David Cassidy as Keith Partridge : lead vocals , rhythm guitar , electric lead guitar , banjo Susan Dey as Laurie Partridge
: vocals , harmony , piano , Hammond organ , percussion Danny Bonaduce as Danny Partridge : vocals , bass guitar Jeremy Gelbwaks as Chris Partridge ( season 1 )
: vocals , drums Brian Forster as Chris Partridge ( seasons 2 -- 4 ) : vocals , drums Suzanne Crough as Tracy Partridge : tambourine , percussion Dave Madden as
Reuben Kincaid : band manager Ricky Segall as Ricky Stevens ( season 4 ) : singer Simone , the family 's pet dog ( season 1 only ) On the show 's soundtrack and
records , none of the actors actually played the indicated instruments , and only Jones and primarily Cassidy sang .
</item 2>

<item 3>
The Partridge Family
Jump up ^ `` TSORT Song Artist 592 -- The Partridge Family '' . TSORT.info . Retrieved June 22 , 2010 . Jump up ^ `` TSORT Album Artist 994 -- The Partridge
Family '' . TSORT.info . Retrieved June 22 , 2010 . Jump up ^ Whitburn , Joel ( 2004 ) . Christmas in the Charts ( 1920 -- 2004 ) . Wisconsin : Record Research
Inc. p. 179 . ISBN 0 - 89820 - 161 - 6 . Jump up ^ Parry , Wayne ( April 10 , 2011 ) . David Cassidy , Danny Bonaduce play Partridge song . Associated Press .
Retrieved 2011 - 04 - 10 . Jump up ^ Coopee , Todd . `` The Partridge Family Game '' . ToyTales.ca . Jump up ^ Shirley , Ian ( 2005 ) . Can Rock & Roll Save the
World ? : An Illustrated History of Music and Comics . SAF Publishing Ltd. p. 88 - 89 .
</item 3>

<item 4>
The Partridge Family
The Partridge Family - wikipedia The Partridge Family Jump to : navigation , search The Partridge Family Genre Musical sitcom Created by Bernard Slade Starring
Shirley Jones David Cassidy Danny Bonaduce Susan Dey Suzanne Crough Jeremy Gelbwaks Dave Madden Brian Forster Theme music composer Diane Hilderbrand Danny
Janssen Wes Farrell Opening theme `` When We 're Singin ' '' ( 1970 -- 71 ) `` C'mon , Get Happy '' ( 1971 -- 74 ) Composer ( s ) George Duning Benny Golson
Warren Barker Hugo Montenegro Shorty Rogers Country of origin United States Original language ( s ) English No. of seasons No. of episodes 96 ( list of episodes
) Production Executive producer ( s ) Bob Claver Producer ( s ) William Bickley Paul Junger Witt Dale McRaven Larry Rosen Mel Swope Cinematography Fred Jackman
, Jr .
</item 4>

<item 5>
The Partridge Family
The shows often contrast suburban life with the adventures of a show - business family on the road . After the first season , more of the show 's action takes
place in their hometown than on tour . History ( edit ) This section needs additional citations for verification . Please help improve this article by adding
citations to reliable sources . Unsourced material may be challenged and removed . ( May 2016 ) ( Learn how and when to remove this template message ) Created
for television by Bernard Slade , the series ' executive producer was Bob Claver . The show was inspired by and loosely based on The Cowsills , a family pop
music group that was famous in the late 1960s . In the show 's early development , the Cowsill children were considered by the producers , but because the
Cowsills were not trained actors and were too old for the roles as scripted , Slade and Claver abandoned that idea . Shirley Jones had already been signed as
mother Shirley Partridge and star of the show . The pilot was filmed in December 1969 . This unaired pilot differs from the pilot broadcast in 1970 .
</item 5>

<item 6>
The Partridge Family
Irving Lippman Camera setup Single - camera Running time 25 minutes Production company ( s ) Screen Gems Television ( 1970 -- 1974 ) Distributor Columbia
Pictures Television ( 1974 -- 84 ; 1989 -- 96 ) DFS Program Exchange ( 1984 -- 87 ) The Program Exchange ( 1987 -- 89 ) Columbia TriStar Television ( 1996 --
2002 ) Sony Pictures Television ( 2002 -- present ) Release Original network ABC Audio format Monaural Original release September 25 , 1970 ( 1970 - 09 - 25 )
-- March 23 , 1974 ( 1974 - 03 - 23 ) Chronology Related shows Getting Together Goober and the Ghost Chasers Partridge Family 2200 A.D. The Partridge Family is
an American musical sitcom starring Shirley Jones and featuring David Cassidy . Jones played a widowed mother , and Cassidy played the oldest of her five
children who embarked on a music career .
</item 6>

<item 7>
The Partridge Family
More than one song was used as the theme song . Season 1 episodes feature the song `` When We 're Singin ' '' , which was replaced in subsequent seasons with ``
C'mon Get Happy '' . `` Five of us , and Mom working all day , we knew we could help her if our music would pay , Danny got Reuben to sell our song , and it
really came together when Mom sang along ... '' ( from `` When We 're Singin ' '' ) Later , under Farrell 's direction , the new version had new lyrics sung to
the `` When We 're Singin ' '' tune . With the new chorus finalized , `` C'mon Get Happy '' showcased the new verse : `` We had a dream , we 'd go travelin '
together , We 'd spread a little lovin ' then we 'd keep movin ' on .
</item 7>

<item 8>
The Partridge Family
The company promoted the show by releasing a series of albums featuring the family band , though David Cassidy and Shirley Jones , who sang background , were
the only cast members who were actually featured on the recordings . As the show and other associated merchandising soared , David Cassidy became a teen idol .
The producers signed Cassidy as a solo act as well . Cassidy began touring with his own group of musicians , performing Partridge songs as well as hits from his
own albums , to thousands of screaming teenagers in major stadiums across the USA , UK , Europe , Japan and Australia . The Partridge Family 's biggest hit came
in 1970 with the song `` I Think I Love You '' , written by Tony Romeo ( who had previously written several of the Cowsills ' hits ) , peaked at Number 1 on the
Billboard charts in December of that year . It sold over five million copies , outselling the Beatles ' `` Let It Be '' , was awarded a gold disc , and made the
group the third fictional artist to have a No. 1 hit ( after The Chipmunks and The Archies ) .
</item 8>

<item 9>
The Partridge Family
( hide ) The Partridge Family David Cassidy Shirley Jones Danny Bonaduce Susan Dey Jeremy Gelbwaks Brian Forster Suzanne Crough Dave Madden Studio albums The
Partridge Family Album Up to Date Sound Magazine A Partridge Family Christmas Card Shopping Bag The Partridge Family Notebook Crossword Puzzle Bulletin Board
Other albums At Home with Their Greatest Hits The World of the Partridge Family Greatest Hits The Definitive Collection Come On Get Happy ! : The Very Best of
The Partridge Family Singles `` I Think I Love You '' `` Does n't Somebody Want to Be Wanted '' `` I 'll Meet You Halfway '' `` I Woke Up in Love This Morning
'' `` It 's One of Those Nights ( Yes Love ) '' `` Breaking Up Is Hard to Do '' `` Looking Through the Eyes of Love '' Related articles List of The Partridge
Family episodes The Partridge Family discography David Cassidy discography Wes Farrell Goober and the Ghost Chasers Partridge Family 2200 A.D. MusicBrainz :
3376b487 - 95b4 - 42e6 - b7f4 - 71cffffcad97 Retrieved from `` https://en.wikipedia.org/w/index.
</item 9>

<item 10>
The Partridge Family
Actor David Cassidy sang lead on most of the records , and actor Shirley Jones can be heard on a few . But the other voices and all the instruments were
recorded by session musicians . The Partridge Family 's instrumental sound was provided by musicians informally known as The Wrecking Crew , who did many of the
pop hits of the day attributed to other performers . The actors pretended to play their instruments . None of the actors sang background ; they lip - synched to
recorded singing by The Love Generation , AKA The Ron Hicklin Singers , composed of brothers John and Tom Bahler , Jackie Ward ( who as Robin Ward had a # 14
hit `` Wonderful Summer '' on Dot Records in 1963 ) , and Ron Hicklin . Actor David Cassidy was originally to lip sync with the rest of the cast , but convinced
Farrell that he could sing and was allowed to join the studio ensemble as the lead singer . He and his step - mother , Shirley , are the only two show actors
allowed to sing for recording . The Partridge Family theme song , produced by Rogers , was shown over opening credits . More than one song was used as the theme
song .
</item 10>
=== END ITEM id=6d4336ebc95e7aee ===
