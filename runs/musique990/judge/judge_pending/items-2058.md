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

=== ITEM id=ed4a9f2d5da6665c ===
Gold sentences and facts:
Sentence 0: "Groovy Little Summer Song" is a song co-written recorded by American country music artist James Otto. It was released in March 2010 as the first single from his album "Shake What God Gave Ya". The song was written by Otto, Al Anderson and Carson Chamberlain.
  Fact 0.0: 'Groovy Little Summer Song' is a song co-written and recorded by American country music artist James Otto.
  Fact 0.1: 'Groovy Little Summer Song' was released in March 2010.
  Fact 0.2: 'Groovy Little Summer Song' was the first single from James Otto's album 'Shake What God Gave Ya'.
  Fact 0.3: 'Groovy Little Summer Song' was written by James Otto, Al Anderson and Carson Chamberlain.
Sentence 1: Sunset Man is the second studio album from American country music singer James Otto, released April 8, 2008 on Warner Bros. Records. The lead-off single, "Just Got Started Lovin' You", reached Number One on the "Billboard" Hot Country Songs charts in May 2008. Following it were "For You" and "These Are the Good Ole Days", both of which peaked in the mid-30s. As of May 2010, the album has sold 389,000 according to Nielsen SoundScan.
  Fact 1.0: Sunset Man is the second studio album from American country music singer James Otto.
  Fact 1.1: Sunset Man was released April 8, 2008 on Warner Bros. Records.
  Fact 1.2: The lead-off single from Sunset Man, 'Just Got Started Lovin' You', reached Number One on the Billboard Hot Country Songs charts in May 2008.
  Fact 1.3: The singles 'For You' and 'These Are the Good Ole Days' followed the lead-off single.
  Fact 1.4: 'For You' and 'These Are the Good Ole Days' both peaked in the mid-30s.
  Fact 1.5: As of May 2010, Sunset Man has sold 389,000 according to Nielsen SoundScan.
Sentence 2: Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self - distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location Burbank, California, U.S. Official website warnerbrosrecords.com
  Fact 2.0: Warner Bros. Records has parent company Warner Music Group.
  Fact 2.1: Warner Bros. Records was founded March 19, 1958.
  Fact 2.2: Warner Bros. Records was founded by James Conkling.
  Fact 2.3: Warner Bros. Records is self-distributed in the US.
  Fact 2.4: WEA International distributes Warner Bros. Records outside the US.
  Fact 2.5: Rhino Entertainment Company distributes Warner Bros. Records re-issues.
  Fact 2.6: Warner Bros. Records has various genres.
  Fact 2.7: Warner Bros. Records has country of origin United States.
  Fact 2.8: Warner Bros. Records is located in Burbank, California, U.S.
  Fact 2.9: Warner Bros. Records has the official website warnerbrosrecords.com.

Retrieved items:
<item 1>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 1>

<item 2>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 2>

<item 3>
La La La (Never Give It Up)
"La La La (Never Give It Up)" is the debut single by Swedish singer and songwriter September. It was released on 2 June 2003 on Stockholm Records and is
featured on September's self-titled debut album, released in 2004. "La La La (Never Give It Up)" peaked at #8 on the Swedish single chart. As of December 2007,
it is ranked as #653 on Best place of all time on the Swedish charts.
</item 3>

<item 4>
My Toot Toot
``My Toot Toot ''also popularly known as`` Do n't Mess with My Toot Toot'' or ``(Do n't Mess with) My Toot Toot ''is a song written by Sidney Simien and
performed by him under his stage name Rockin 'Sidney. Simien wrote the song and released it on the Maison de Soul Records label in Ville Platte, Louisiana. In
October 1984, he included the tune on his third album, My Zydeco Shoes Got the Zydeco Blues, recording the entire album at his home studio in Lake Charles and
playing all the instruments himself.
</item 4>

<item 5>
June Rochelle
June Rochelle is an American contemporary gospel singer, songwriter, executive media producer, editor, and talent scout from Indianapolis, Indiana. Her music
infuses gospel, soul, pop, r&b, and jazz. Her debut album, "Changing Places", garnered a Grammy ballot. Her next albums are "Play This", and "June Rochelle
Christmas" ' Rochelle is the first African-American to headline ABC's-RTV6 Circle of Lights. She was previously a backing vocalist for Diana Ross and Celine
Dion. June Rochelle is also the founder of "Good Deeds People" a "public-benefit" charity and June Rochelle Media.
</item 5>

<item 6>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 6>

<item 7>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 7>

<item 8>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 8>

<item 9>
Cool It Now
With the group now signed to MCA Records, "Cool It Now" (and the album from which it came) was given more extensive and widespread promotion than any single
from their previous album (which had been released through a smaller, independent label), and helped bring the group a bigger fan base. The song was the group's
first top 10 pop single, peaking at number four on the pop chart, and their second number one R&B hit.
</item 9>

<item 10>
Asian Man Records
Asian Man Records is a DIY record label run by Mike Park in Monte Sereno, California. Park started a record label and began releasing music in 1989 under the
name Dill Records, with the Asian Man label established May 1996.
</item 10>

<item 11>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 11>

<item 12>
Tom Browne (trumpeter)
Tom Browne (born October 30, 1954 in Queens, New York, United States) is an American jazz trumpeter, who rose to prominence first through his early work with
Sonny Fortune, and scored two major hits in 1980 and 1981: the No. 1 US "Billboard" R&B single "Funkin' for Jamaica (N.Y.)" and the No. 4 US R&B single, "Thighs
High (Grip Your Hips and Move)". Later in 1982 he released a minor hit called, "Fungi Mama (bebopafunkadiscolypso)" which was also recorded on the Arista record
label. It reached number 58 in the UK chart.
</item 12>

<item 13>
Blank Unstaring Heirs of Doom
Blank Unstaring Heirs of Doom is a "best of" recording by Jana Hunter in 2005. It is the first release on Devendra Banhart's Gnomonsong record label. The album
was recorded on two- and four-track recorders, and computers. Most of the recording was done by Jana herself in Texas.
</item 13>

<item 14>
Sonic Youth Recordings
Sonic Youth Recordings (sometimes referred to as SYR) is a record label established by American alternative rock band Sonic Youth in 1996. SYR was set up to
allow the band to release records by themselves and their friends without the commercial pressures of a major label. As a result, the work on this label tends
towards free improvisation and experimental music.
</item 14>

<item 15>
Little Green (song)
"Little Green" is a song composed and performed by Joni Mitchell. It is the third track on her 1971 album "Blue".
</item 15>

<item 16>
Groovy Decay
In 2007, Yep Roc Records remastered "Groovy Decay" and made it available exclusively as a digital download on its website. The download includes the bonus
tracks, "How Do You Work this Thing?", "It Was the Night", and "Falling Leaves", as well as demo versions of four of the album's tracks as previously issued on
"Groovy Decoy". The demo of "Midnight Fish" is the only "Groovy Decoy" track not included on this re-issue.
</item 16>

<item 17>
Just Be Free
Just Be Free is a demo album released by Warlock Records featuring music recorded by American singer Christina Aguilera. After finishing her run on "The New
Mickey Mouse Club", a then fifteen-year-old Aguilera began recording the album with New Jersey-based producers Roberts Alleca and Michael Brown. The pair gave
Aguilera the opportunity to use a recording studio and presented her with demo music with the understanding that they could use the material for their own
purpose, but also claiming they would not commercially release the recordings. Musically, the album consisted of dance style tracks as well as ballads, and saw
Aguilera performing in Spanish language songs. The record was conceived to showcase Aguilera's vocals in an effort to reach out to record labels, a venture
which actually backfired after the recordings were not very well received among critics. Six years after the completion of the album and Aguilera had achieved
mainstream success, Brown and Allecca released the record and "Just Be Free" has sold over 128,000 copies in the United States.
</item 17>

<item 18>
Marcia Griffiths & Friends
Marcia Griffiths & Friends is a studio album by a Jamaican reggae female singer, Marcia Griffiths, released on October 30, 2012, under VP Records. No other
female vocalist has charted hits in as wide a range of styles in the genre, and the album was released as a tribute to this great lady, Marcia Griffiths, a one
of a kind of performer with a truly unique history in the music. Penthouse productions presents the album as two CD collection "Marcia Griffiths & Friends",
with 38 duets recorded in collaboration with the label.
</item 18>

<item 19>
That's All Right
Elvis Presley's version was recorded in July 1954. Its catalogue number was Sun 209. The label reads ``That's All Right ''(omitting`` Mama'' from the original
title), and names the performers as Elvis Presley, Scotty and Bill. Arthur Crudup was credited as the composer on the label of Presley's single, but even after
legal battles into the 1970s, was reportedly never paid royalties. An out - of - court settlement was supposed to pay Crudup an estimated $60,000 in back
royalties, but never materialized. Crudup had used lines in his song that had been present in earlier blues recordings, including Blind Lemon Jefferson's 1926
song ``That Black Snake Moan ''.
</item 19>

<item 20>
Groovin' with Golson
Groovin' with Golson is the sixth album by saxophonist Benny Golson featuring performances recorded in 1959 and originally released on the New Jazz label.
</item 20>

<item 21>
Ace Fu Records
Ace Fu Records is an independent record label founded in 1998 by Eric Speck. It is located in Williamsburg, Brooklyn. The label went on indefinite hiatus in
2007.
</item 21>

<item 22>
Equity Music Group
Equity Music Group was an American country music record label founded in 2003 by singer Clint Black. The label was distributed by Koch Entertainment (now E1
Entertainment).
</item 22>

<item 23>
You Left the Water Running
Ten years later, Marsh was mailed a promo copy of "You Left the Water Running" by Redding on Stone Records (the flipside was an instrumental called "The Otis
Jam", which was produced by John Fred, of "Judy in Disguise (with Glasses)" fame). Marsh was fascinated by the song, and mentioned the new single to several
friends, including his attorney, who also happened to represent the Redding estate. He soon found out that Stone Records had not obtained the Redding family's
permission to release the long-lost demo recording, and demanded the single be pulled from circulation.
</item 23>

<item 24>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 24>

<item 25>
Just the Two of Us (Grover Washington Jr. song)
``Just the Two of Us ''Single by Grover Washington Jr. & Bill Withers from the album Winelight B - side`` Make Me a Memory (Sad Samba)'' Released February 1981
Recorded 1980 Genre R&B jazz Length 7: 23 (album version) 3: 58 (7 ''edit) Label Elektra Records Songwriter (s) Bill Withers, Ralph MacDonald, William Salter
Producer (s) Grover Washington Jr., Ralph MacDonald Grover Washington Jr. singles chronology ``Winelight'' (1980)`` Just the Two of Us ''(1981) ``Be Mine
(Tonight)'' (1982)`` Winelight ''(1980) ``Just the Two of Us'' (1981)`` Be Mine (Tonight) ''(1982)
</item 25>

<item 26>
She's a Rainbow
London Genre Psychedelic pop baroque pop psychedelic rock Length 2: 48 (US promo single edit) 4: 10 (US single) 4: 35 (album version) Label London (US) Decca
(UK) Songwriter (s) Jagger / Richards Producer (s) The Rolling Stones The Rolling Stones US singles chronology ``In Another Land ''(1967)`` She's a Rainbow''
(1967) ``Jumpin 'Jack Flash ''(1968) Their Satanic Majesties Request track listing 10 tracks Side one`` Sing This All Together'' ``Citadel ''`` In Another
Land'' ``2000 Man ''`` Sing This All Together (See What Happens)'' Side two ``She's a Rainbow ''`` The Lantern'' ``Gomper ''`` 2000 Light Years from Home'' ``On
with the Show ''
</item 26>

<item 27>
Jag tror på sommaren
Jag tror på sommaren is a summertime song written by Stig Olin, and recorded by Mats Olin and released as a single in 1967. The Mats Olin recording beame a
Svensktoppen hit for 12 weeks between 21 May-6 August 1967.
</item 27>

<item 28>
Play That Funky Music
``Play That Funky Music ''Single by Wild Cherry from the album Wild Cherry B - side`` The Lady Wants Your Money'' Released April 1976 Format 7 - inch single
Genre Funk rock Length 5: 00 (album version) 3: 12 (single version) Label Epic Songwriter (s) Rob Parissi Producer (s) Rob Parissi Wild Cherry singles
chronology ``Get Down ''(1973)`` Play That Funky Music'' (1976) ``Baby Do n't You Know ''(1977)`` Get Down'' (1973) ``Play That Funky Music ''(1976)`` Baby Do
n't You Know'' (1977)
</item 28>

<item 29>
Jive Records
Jive Records was an American record label under the RCA Music Group formed in 1981 by Zomba Records. Formerly headquartered in New York City, the label was best
known for a string of successes with hip hop artists in the 1980s, and also in teen pop and boy bands during the 1990s and early 2000s.
</item 29>

<item 30>
Bob Shad
Robert "Bob" Shad (born Abraham Shadrinsky; February 12, 1920 – March 13, 1985) was an American record producer and record label owner. He produced the first
album by Big Brother and the Holding Company (featuring Janis Joplin). Among his more successful labels were Time Records, Brent Records, and Mainstream
Records.
</item 30>

<item 31>
Gossip Candy
Gossip Candy is an extended play by Japanese recording artist and songwriter Kumi Koda. It was released on July 7, 2010, by Koda's record label, Rhythm Zone.
Koda's fifth extended play, "Gossip Candy" consists of five recordings; "Lollipop, Inside Fishbowl, Outside Fishbowl, For You," and a cover of "Got to Be Real",
originally performed by Cheryl Lynn. It was released in three different formats: Digital EP, CD and CD+DVD. The CD only version was re-released as the "Dream
Music Park" edition with a bonus baseball cap. The "Dream Music Park" concert was later released on the CD+2DVD edition of "Dejavu.
</item 31>

<item 32>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 32>

<item 33>
Sony Music
In 2004, SME and Bertelsmann Music Group merged as Sony BMG Music Entertainment. When Sony acquired BMG's half of the conglomerate in 2008, Sony BMG reverted to
the SME name. The buyout led to the dissolution of BMG, which then relaunched as BMG Rights Management. Out of the "Big Three" record companies, with Universal
Music Group being the largest and Warner Music Group, SME is middle-sized.
</item 33>

<item 34>
I'm Still in Love with You (Al Green album)
I'm Still in Love with You is the fifth studio album by the American gospel and soul singer Al Green, released on October 23, 1972, on Hi Records. Recording
sessions took place during 1972. The album was produced solely by Willie Mitchell. The album peaked at number four on the US "Billboard" 200 and number one on
the US Top R&B/Hip-Hop Albums and produced four singles: "Love and Happiness" which was rated ninety-eight on "Rolling Stones"'s 500 Greatest Songs of All Time
as well as "I'm Still in Love with You" and "Look What You Done for Me" which were top five hits on the US Pop Chart. In 2003, the album was ranked number 285
on the 500 greatest albums of all time by "Rolling Stone".
</item 34>

<item 35>
Sunset Man
Sunset Man is the second studio album from American country music singer James Otto, released April 8, 2008 on Warner Bros. Records. The lead-off single, "Just
Got Started Lovin' You", reached Number One on the "Billboard" Hot Country Songs charts in May 2008. Following it were "For You" and "These Are the Good Ole
Days", both of which peaked in the mid-30s. As of May 2010, the album has sold 389,000 according to Nielsen SoundScan.
</item 35>

<item 36>
Gameface
Gameface is the debut studio album by Filipino pop/R&B singer Jay R, released in the Philippines in August 2003 by Universal Records. He produced the album
together with Ray Brown and Troy Johnson, in partnership with NuLife and his record label. To date, the album has reached Platinum status by the Philippine
Association of the Record Industry (PARI), denoting over 30,000 units sold in the country.
</item 36>

<item 37>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 37>

<item 38>
Kontor Records
Kontor Records is a record label based in Hamburg, Germany. The label's artist roster includes ATB, Tiësto and Scooter. Jens Thele is the head manager of Kontor
and is also the manager of Scooter.
</item 38>

<item 39>
Meteor Records
The label was not a success and by 1956 it was clear that the growing teenage rock 'n roll market was not buying Southern based blues. In 1957 Meteor Records
issued its last recording and the Bihari brothers consolidated their labels in Los Angeles. The last issue by Meteor was in late 1957. Although the label did
not succeed economically, it was an innovative effort on the part of the Bihari brothers to broaden the musical base.
</item 39>

<item 40>
Let There Be Love (1953 Joni James album)
Let There Be Love is Joni James debut album, recorded in 1953 and released by MGM Records at the end of the year. It was released in a four-disc 10-inch 78-rpm
record box, in both a two-disc 7-inch 45-rpm extended-play foldout album and a four-disc 45-rpm regular-play box and on a 10-inch 33⅓-rpm album. The serial
number, 222, coincidentally included James's lucky number, "22," which appeared in many of her record serial numbers all over the world.br
</item 40>

<item 41>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 41>

<item 42>
Crystal Kay
After releasing her debut single "Eternal Memories" (1999) Crystal Kay gained fame for her third studio album, "Almost Seventeen" (2002), which debuted at
number 2 on the Japanese Oricon charts. "Almost Seventeen" eventually sold over 400,000 copies and was certified platinum by the Recording Industry Association
of Japan. Crystal Kay, formerly signed to Epic Records, a sub-label of Sony Music Japan for 12 years, suddenly transferred to Delicious Deli Records, a
sub-label of Universal Music Japan in 2011.
</item 42>

<item 43>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 43>

<item 44>
Hux Records
Hux Records is a British record label based in England, which was launched in 1998. They specialise in releasing old material, especially in unreleased BBC
recordings such as John Peel Sessions and BBC Radio 1 concerts. Hux has gained a reputation as an excellent independent record label, offering an eclectic
selection of classic archive recordings. Hux has also re-released recordings by such artists as Malcolm Morley's Sam Apple Pie and Help Yourself; and Man's
debut album, which was recorded in 1976 but not released latterly (the master tapes were lost and only discovered recently).
</item 44>

<item 45>
Select Records
Select Records is an American record label. Among its most popular acts were the Real Roxanne, Chubb Rock, AMG, The Jerky Boys, Kid 'n Play, UTFO, Whistle, and
Gary Private. From 1990 to 1995, it had a distribution deal with Elektra Records and is still distributed by the Warner Music Group's Alternative Distribution
Alliance. It also had a dance-music sub-label called Active Records.
</item 45>

<item 46>
Sony Music
In 1929, ARC was founded through a merger of several smaller record companies, which, ultimately, transformed into one enterprise known as SME. In the depths of
the Great Depression, the Columbia Phonograph Company (founded in 1888) in the U.S. (including its Okeh Records subsidiary) was acquired by ARC in 1934.
</item 46>

<item 47>
Foolin' Myself
Foolin' Myself is an album of trio performances by the American jazz pianist Jaki Byard recorded in 1988 and released on the Italian Soul Note label.
</item 47>

<item 48>
Wild Thing (Tone Lōc song)
``Wild Thing ''Single by Tone Lōc from the album Lōc - ed After Dark Released January 1989 Recorded Genre Rap rock Length 4: 23 Label Delicious Vinyl Songwriter
(s) Anthony Terrell Smith, Matt Dike, Marvin Young Producer (s) Matt Dike, Michael Ross Tone Lōc singles chronology`` Wild Thing'' (1989) ``Funky Cold Medina
''(1989)`` Wild Thing'' (1989) ``Funky Cold Medina ''(1989)
</item 48>

<item 49>
Giannis Poulopoulos
Poulopoulos sang regularly in a music hall in Plaka. He recorded four or five 45rpm disks for Columbia Records, which are now difficult to find as he soon
agreed to record for Lyra, for whom he recorded three songs by Mikis Theodorakis. In 1965 he was the first performer of four songs written by Manos Loïzos.
Around the same time he also had a successful hit with "Mi mu thymonis matia mou" (Don't be angry with me, my love) composed by Stavros Koujioumtzis.
</item 49>

<item 50>
Small Factory
Small Factory was an American indie rock band formed in 1991 and based in Providence, R.I.. The group was well regarded as an exemplar of 1990s indie rock
although they never achieved great success or influence. The band broke up in 1995, and Dave Auchenbach formed Flora Street, while the other two members
continued working together as The Godrays. Phoebe Summersquash later voiced a character on the TV series Downtown, and in 2005 appeared in Sarah Silverman's
film "Jesus Is Magic." Alex Kemp moved to Chicago and formed the band Assassins with Joe Cassidy, Aaron Miller, Merritt Lear and David Golitko. After signing
with the major label Arista, the album was subsequently never released as the label's president L.A. Reid was fired and the holding company, BMG, briefly closed
the company.
</item 50>

<item 51>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 51>

<item 52>
Desde El Principio
"Desde El Principio" also came to be the duo's final album for the Sony Music Entertainment label, a company they after a series of mergers in various forms had
been signed to for some fifteen years (CBS Records Spain, Epic Records Spain, CBS-Epic Spain, eventually a sublabel to Sony Music Spain, today a subsidiary to
the multinational Sony BMG Music Entertainment conglomerate). In 2006 Azúcar Moreno returned to their previous label EMI Music for the album "Bailando Con
Lola".
</item 52>

<item 53>
Statiras Records
Statiras Records is a sub-label of Progressive Records which Progressive founder Gus Statiras launched in the 1980s that recorded jazz musical artists for
release on LP and CD.
</item 53>

<item 54>
Post-punk
During the initial punk era, a variety of entrepreneurs interested in local punk-influenced music scenes began founding independent record labels, including
Rough Trade (founded by record shop owner Geoff Travis) and Factory (founded by Manchester-based television personality Tony Wilson). By 1977, groups began
pointedly pursuing methods of releasing music independently , an idea disseminated in particular by the Buzzcocks' release of their Spiral Scratch EP on their
own label as well as the self-released 1977 singles of Desperate Bicycles. These DIY imperatives would help form the production and distribution infrastructure
of post-punk and the indie music scene that later blossomed in the mid-1980s.
</item 54>

<item 55>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 55>

<item 56>
Sound of Love
Sound of Love is a live album by jazz drummer Paul Motian recorded at the Village Vanguard in 1995 and on the Winter & Winter label in 1997.
</item 56>

<item 57>
Summer Soft
Summer Soft is an album by American trumpeter Blue Mitchell recorded in 1977 and released on the Impulse! label in 1978.
</item 57>

<item 58>
Back of My Mind
Back of My Mind is the fourth studio album by singer Christopher Cross, released in 1988 through Warner Bros. Records. After both the album and its singles
failed to chart in the United States (although "I Will (Take You Forever)" did chart in several other countries) and due in large part to the general decline in
sales beginning with "Another Page" (1983), Cross was soon released from Warner Bros. "Swept Away" was previously heard on a few episodes of the TV show
"Growing Pains" in 1987. It would be nearly five years until Cross signed a new recording contract with BMG and release a new album, "Rendezvous", in 1993.
</item 58>

<item 59>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 59>

<item 60>
Groovy Situation
"Groovy Situation" is a 1969 song written by Russell Lewis and Herman Davis, and first recorded by Mel and Tim. It became a hit single when recorded by Gene
Chandler on Mercury Records in 1970, in a version produced by Chandler.
</item 60>

<item 61>
Three Gut Records
Three Gut Records was a Guelph, Ontario, Canada based independent record label. It was founded in 1999 by Lisa Moran and Tyler Clarke Burke as a vehicle for
releasing albums by their friends; it became an influential player in Canadian music with the breakout success of the Constantines' self-titled 2001 release on
the label. Three Gut releases were distributed by Outside Music.
</item 61>

<item 62>
Hamburg Records
Hamburg Records is a Hamburg, Germany based independent record label and artist management owned by Pyogenesis vocalist Flo V. Schwarz.
</item 62>

<item 63>
Phonograph record
For collectable or nostalgia purposes, or for the benefit of higher-quality audio playback provided by the 78 rpm speed with newer vinyl records and their
lightweight stylus pickups, a small number of 78 rpm records have been released since the major labels ceased production. One of the first attempts at this was
in the 1950s, when inventor Ewing Dunbar Nunn founded the label Audiophile Records, which released, in addition to standard 33 1/3 rpm LPs, 78 rpm-mastered
albums that were microgroove and pressed on vinyl (as opposed to traditional 78s, with their shellac composition and wider 3-mil sized grooves). This was done
by the label mainly to take advantage of the wider audio frequency response that faster speeds like 78 rpm can provide for vinyl microgroove records, hence the
label's name (obviously catering to the audiophiles of the 1950s "hi-fi" era, when stereo gear could provide a much wider range of audio than before). Also in
the late 1950s, Bell Records released a few budget-priced 7" microgrooved records at 78 rpm.
</item 63>

<item 64>
All That Echoes
All That Echoes is the sixth studio album by American singer-songwriter Josh Groban, produced by Rob Cavallo. The album debuted at number one on the "Billboard"
200, selling 145,000 copies in its first week. The album has sold 532,000 copies in the United States as of April 2015.
</item 64>

<item 65>
Happy Birthday to You
None of the early appearances of the ``Happy Birthday to You ''lyrics included credits or copyright notices. The Summy Company registered a copyright in 1935,
crediting authors Preston Ware Orem and Mrs. R. R. Forman. In 1988, Warner / Chappell Music purchased the company owning the copyright for US $25 million, with
the value of`` Happy Birthday'' estimated at US $5 million. Based on the 1935 copyright registration, Warner claimed that the United States copyright will not
expire until 2030, and that unauthorized public performances of the song are illegal unless royalties are paid to Warner. In one specific instance in February
2010, these royalties were said to amount to US $700. By one estimate, the song is the highest - earning single song in history, with estimated earnings since
its creation of US $50 million. In the European Union, the copyright for the song expired on January 1, 2017.
</item 65>

<item 66>
Trigger Happy!
Trigger Happy! is the sole album led by American jazz double bassist Trigger Alpert which was recorded in 1956 for the Riverside label. The album was also
issued under Zoot Sims Al Cohn and Tony Scott's names as East Coast Sounds.
</item 66>

<item 67>
Biltmore Records
Biltmore Records was a United States based record label active from 1949 through 1951. The label was headquartered in New York City. Biltmore Records were often
reissues of recordings no longer in the catalogues of other labels. When RCA Victor found out that Biltmore were making unauthorized reissues of material
originally recorded by Victor, they sued Biltmore, putting Biltmore out of business.
</item 67>

<item 68>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 68>

<item 69>
Go Down Records
Go Down Records is an independent record label based in Savignano sul Rubicone, Italy. It was founded by Leonardo Cola and Max Ear, also part of the Italian
band OJM.
</item 69>

<item 70>
Voices of Wonder
Voices of Wonder aka Voice of Wonder Records was one of the most important rock record labels in Oslo, Norway in the early 1990s. The label was fronted by a
small and intimate record store on Olaf Ryes plass, which in addition to the labels own artists specialized in the English Earache Records and the American Sub
Pop labels.
</item 70>

<item 71>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 71>

<item 72>
Love King
Love King is the third studio album by American recording artist and producer The-Dream, released June 29, 2010, on Radio Killa Records with distribution by Def
Jam Recordings. He produced the album with Christopher "Tricky" Stewart and Los Da Mystro. It expands on the suite-like production style and lyrical themes of
The-Dream's previous albums. His lyrics are characterized by arrogance and swagger, and deal with traditional R&B themes such as love, sex, money, and
infidelity. "Love King" has been noted by music writers for its layered musical elements and detailed production.
</item 72>

<item 73>
Lazy Love
"Lazy Love" is a song by American recording artist Ne-Yo, premiere online on May 14, 2012. It officially impacted Urban radio on May 29, 2012 and was released
on June 12, 2012 by Motown Records for purchase as a digital download. It is the first single from his album "R.E.D." The music video for the song premiered on
June 11, 2012. The song peaked at #25 on the "Billboard" Hot R&B/Hip Hop Songs chart. The music video was directed by Diane Martel.
</item 73>

<item 74>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 74>

<item 75>
Soundsigns
Soundsigns is an album by the American jazz saxophonist Dewey Redman of performances recorded in 1978 for the Galaxy label.
</item 75>

<item 76>
Atomic Playboys
Atomic Playboys is the first studio album by guitarist Steve Stevens, released in 1989 through Warner Bros. Records; a remastered edition containing two bonus
tracks was reissued on August 5, 2013 through Rock Candy Records. The album reached No. 119 on the U.S. "Billboard" 200 chart. The cover art was done by
surrealist artist H.R. Giger, who designed the Xenomorph creature in the "Alien" film series.
</item 76>

<item 77>
I'm Leaving It Up to You
``I'm Leaving It Up to You ''Single by Dale & Grace from the album I'm Leaving It Up to You B - side`` Stop and Think It Over'' Released September 1963 Format
45 rpm Recorded 1963 Genre Pop, doo - wop Length 2: 13 Label Montel Songwriter (s) Don F. Harris, Dewey Terry Producer (s) Sam Montel Dale & Grace singles
chronology ``I'm Leaving It Up to You ''(1963)`` Stop and Think It Over'' (1964) ``I'm Leaving It Up to You ''(1963)`` Stop and Think It Over'' (1964)
</item 77>

<item 78>
Barefoot on the Beach
Barefoot on the Beach is a smooth jazz album by American singer-songwriter Michael Franks, released in 1999 by Windham Hill Records.
</item 78>

<item 79>
Pretty/Groovy
Pretty/Groovy is an album by jazz trumpeter Chet Baker recorded in 1953 and 1954 (with one track from 1957) and released on the World Pacific label in 1958. The
album compiles tracks previously released on the 1953 10 inch LP "Chet Baker Quartet featuring Russ Freeman" along with previously unissued recordings.
</item 79>

<item 80>
Tantalizingly Hot
Tantalizingly Hot is the sixth album by American recording artist Stephanie Mills, released in 1982 and was produced by James Mtume & Reggie Lucas and Ashford &
Simpson. It was her first release, by default, on Casablanca Records. In 1981, oil magnate and industrialist Marvin Davis (1925–2004) and financier Marc Rich
(1934–2013) bought Twentieth Century-Fox Film Corporation, which owned her previous label, 20th Century-Fox Records, for a grand total of $703 million.
</item 80>

<item 81>
Permission to Fly
Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt. On July 22, 2008, the album was released to all Limited Too
stores only and in September the album was released on iTunes. On August 26, 2008 the album was given a physical release. The worldwide premiere of the album
was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time. The encore also aired on July 21, 2008 at 10:00 a.m.
Pacific Time and 1:00 p.m. Eastern Time. For unknown reasons, the album was removed from the iTunes Store on September 19, 2008.
</item 81>

<item 82>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 82>

<item 83>
Groovy Little Summer Song
"Groovy Little Summer Song" is a song co-written recorded by American country music artist James Otto. It was released in March 2010 as the first single from
his album "Shake What God Gave Ya". The song was written by Otto, Al Anderson and Carson Chamberlain.
</item 83>

<item 84>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 84>

<item 85>
EmArcy Records
EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic
spelling of "MRC", the initials for Mercury Record Company.
</item 85>

<item 86>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 86>

<item 87>
Sony Music
Wallerstein, who was promoted at the end of 1947 from president to chairman of the record company, restored Columbia's status as a leading record company and
spearheaded the successful introduction of the long playing (LP) record before he retired as Columbia's chairman in 1951. James Conkling then became head of
Columbia Records. Also in 1951, Columbia severed its ties with the EMI-owned record label of the same name and began a UK distribution deal with Philips
Records, whereas Okeh Records continued to be distributed by EMI on the Columbia label.
</item 87>

<item 88>
Guitar Moods
Guitar Moods is an album by American jazz guitarist Mundell Lowe featuring tracks recorded in 1956 for the Riverside label.
</item 88>

<item 89>
Stevie Wonder
Wonder was put in the care of producer and songwriter Clarence Paul, and for a year they worked together on two albums. Tribute to Uncle Ray was recorded first,
when Wonder was still 11 years old. Mainly covers of Ray Charles's songs, it included a Wonder and Paul composition, ``Sunset ''. The Jazz Soul of Little Stevie
was recorded next, an instrumental album consisting mainly of Paul's compositions, two of which,`` Wondering'' and ``Session Number 112 '', were co-written with
Wonder. Feeling Wonder was now ready, a song,`` Mother Thank You'', was recorded for release as a single, but then pulled and replaced by the Berry Gordy song
``I Call It Pretty Music, But the Old People Call It the Blues ''as his début single; released summer 1962, it almost broke into the Billboard 100, spending one
week of August at 101 before dropping out of sight. Two follow - up singles,`` Little Water Boy'' and ``Contract on Love '', both had no success, and the two
albums, released in reverse order of recording -- The Jazz Soul of Little Stevie in September 1962 and Tribute to Uncle Ray in October 1962 -- also met with
little success.
</item 89>

<item 90>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 90>

<item 91>
Aretha Franklin
After turning 18, Franklin confided to her father that she aspired to follow Sam Cooke to record pop music. Serving as her manager, C.L. agreed to the move and
helped to produce a two - song demo that soon was brought to the attention of Columbia Records, who agreed to sign her in 1960. Franklin was signed as a ``five
- percent artist ''. During this period, Franklin would be coached by choreographer Cholly Atkins to prepare for her pop performances. Before signing with
Columbia, Sam Cooke tried to persuade Franklin's father to have his label, RCA sign Franklin. He had also been courted by local record label owner Berry Gordy
to sign Franklin and her elder sister Erma to his Tamla label. Franklin's father felt the label was not established enough yet. Franklin's first Columbia
single,`` Today I Sing the Blues'', was issued in September 1960 and later reached the top ten of the Hot Rhythm & Blues Sellers chart.
</item 91>

<item 92>
Let the Jukebox Keep On Playing
"Let the Jukebox Keep On Playing" is a 1955 country song written by Carl Perkins. It was released on October 22, 1955 by Sun Records as a 78 and 45 single, 224,
b/w "Gone, Gone, Gone". The song was a follow-up to "Turn Around", released on Flip.
</item 92>

<item 93>
Groove Games
Groove Games was a Canadian developer and publisher of video game. Established in 2001, Groove Games had published more than 20 retail game titles on the PC,
Xbox, and PlayStation 2 platforms.
</item 93>

<item 94>
Happy Birthday to You
None of the early appearances of the ``Happy Birthday to You ''lyrics included credits or copyright notices. The Summy Company registered a copyright in 1935,
crediting authors Preston Ware Orem and Mrs. R. R. Forman. In 1988, Warner / Chappell Music purchased the company owning the copyright for US $25 million, with
the value of`` Happy Birthday'' estimated at US $5 million. Based on the 1935 copyright registration, Warner claimed that the United States copyright will not
expire until 2030, and that unauthorized public performances of the song are illegal unless royalties are paid to Warner. In one specific instance in February
2010, the royalty for a single use was said to be US $700. By one estimate, the song is the highest - earning single song in history, with estimated earnings
since its creation of US $50 million. In the European Union, the copyright for the song expired on January 1, 2017.
</item 94>

<item 95>
Sony Music
Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation
of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in
1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony
Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
</item 95>

<item 96>
Strange Little Girl
"Strange Little Girl" by the Stranglers was released in the UK in 1982 as their last single while signed to Liberty Records (part of EMI). By the time of
release, the band had already decided to leave the label for Epic Records, and this last single was part of the severance deal, along with the compilation
album, "The Collection 1977-1982".
</item 96>

<item 97>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 97>

<item 98>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 98>

<item 99>
Graeme Goodall
Graeme Goodall (1932 – 3 December 2014) was an Australian recording engineer and record label owner who was a key figure in the early days of Jamaica's
recording industry, constructing several of the Island's studios, co-founding Island Records, and operating other labels in the United Kingdom releasing
Jamaican music.
</item 99>

<item 100>
Chemical Heart
"Chemical Heart" was the first single released from Grinspoon's third studio album "New Detention" in 2002. It was a surprising change for fans because the
grunge rock band had released ballads before, but they had never released one as their first single, and most people were expecting a hard rocking song like the
later released single "Lost Control". The single marked a change in the band that could be seen after the year-long break they took from touring and recording,
this time working with the record label Sony Universal, a joint venture with Sony BMG and Universal Music Group, instead of their low-key indie label Grudge
Records.
</item 100>
=== END ITEM id=ed4a9f2d5da6665c ===

=== ITEM id=e4803f96238bead9 ===
Gold sentences and facts:
Sentence 0: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 0.0: Pulaski High School is a public high school in Pulaski, Wisconsin.
  Fact 0.1: Pulaski High School is in Brown County, Wisconsin.
  Fact 0.2: The school district of Pulaski High School also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 0.3: Pulaski High School serves students in grades 9 through 12.
  Fact 0.4: Pulaski High School's mascot is the Red Raider.
Sentence 1: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 1.0: Quinn was born in Green Bay, Wisconsin.
  Fact 1.1: Quinn was a realtor.
  Fact 1.2: Quinn served on the Green Bay Common Council.
  Fact 1.3: Quinn served on the Brown County, Wisconsin Board of Supervisors.
  Fact 1.4: Quinn served on the local Board of Education.
  Fact 1.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 1.6: Quinn was a Republican.
Sentence 2: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 2.0: John C. Petersen lived from November 2, 1842 to July 10, 1887.
  Fact 2.1: John C. Petersen was an American butcher and farmer from Appleton, Wisconsin.
  Fact 2.2: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 2.3: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 2.4: John C. Petersen was re-elected the next year as a 'Greenback Democrat'.
  Fact 2.5: John C. Petersen was opposed in his re-election by a Democrat.
Sentence 3: WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated Shirley in the Town of Glenmore in southeastern Brown County.
  Fact 3.0: WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin.
  Fact 3.1: WAPL serves the Green Bay and Appleton-Oshkosh areas.
  Fact 3.2: WAPL is owned by Woodward Communications.
  Fact 3.3: WAPL has studios on College Avenue in Appleton.
  Fact 3.4: WAPL has transmitting facilities located near the WGBA Tower west of unincorporated Shirley.
  Fact 3.5: The WGBA Tower is in the Town of Glenmore in southeastern Brown County.

Retrieved items:
<item 1>
WKIB
WKIB (96.5 FM, "Mix 96.5") is a Top 40 music formatted radio station licensed to Anna, Illinois, and serving the Cape Girardeau, Missouri, area. The station's
transmitter is located in a rural area north of Cape Girardeau.
</item 1>

<item 2>
WNFL
WNFL (1440 AM) is an American all-sports radio station located in Green Bay, Wisconsin. The station is locally owned and operated by Midwest Communications,
which owns six other stations in Northeast Wisconsin. WNFL is an affiliate of Fox Sports Radio, carrying much of their line-up. It airs one minute news updates
from CBS at approximately 45 minutes past the hour. In addition to the station's sports-talk offerings, WNFL airs Milwaukee Bucks basketball play-by-play and
local high school football and basketball games. Milwaukee Brewers baseball games during the work week are also on WNFL, with night and weekend games on sister
station WTAQ.
</item 2>

<item 3>
WRGV
WRGV (107.3 FM) is a radio station licensed to serve the community of Pensacola, Florida, United States. The station is currently owned by iHeartMedia, Inc. and
the broadcast license is held by Clear Channel Broadcasting Licenses, Inc. WRGV broadcasts an urban contemporary music format to the greater Pensacola, Florida,
and Mobile, Alabama, area. Its studios are located located inside the building of unrelated television station WKRG on Broadcast Drive in Mobile, and the
transmitter is near Robertsdale, Alabama.
</item 3>

<item 4>
WCTW
WCTW ("98.5 The Cat") is a hot adult contemporary music formatted radio station licensed to Catskill, New York, and serving Columbia and Greene counties as well
as the upper Hudson Valley, the southern Capital District, and Berkshire County, Massachusetts. The station is owned by iHeartMedia and broadcasts at 4.7 kW ERP
from the center tower of the three-tower array used by former sister station WCKL, on Route 9-G in Greenport, New York. WCTW's signal can be received as far
north as Albany and as far south as Poughkeepsie; however, the station begins to mix with co-channel WCKM-FM and WTRY-FM (on 98.3) north of Albany.
</item 4>

<item 5>
WOLR
WOLR (91.3 FM) is a Christian contemporary music formatted radio station licensed to serve the community of Lake City, Florida, United States. The station's
broadcast license is held by Faith Radio Network, Inc.
</item 5>

<item 6>
WRMN
WRMN (1410 AM) is an American radio station licensed to serve the community of Elgin, Illinois. The station's broadcast license is held by Elgin Community
Broadcasting LLC.
</item 6>

<item 7>
WKWL
WKWL (1230 AM) is a radio station licensed to serve the community of Florala, Alabama. The station is owned by Florala Broadcasting Co., Inc. It airs a Classic
Pop format to the central Florida Panhandle and central southern Alabama.
</item 7>

<item 8>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 8>

<item 9>
WNAM
WNAM (1280 AM) is an adult standards formatted radio station licensed to Neenah-Menasha, Wisconsin, that serves the Appleton-Oshkosh area. The station is owned
by Cumulus Media. It uses the "America's Best Music" format supplied by co-owned Westwood One, that combines soft oldies and soft adult contemporary music with
a few standards songs each hour.
</item 9>

<item 10>
WAPL
WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is
owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated
Shirley in the Town of Glenmore in southeastern Brown County.
</item 10>
=== END ITEM id=e4803f96238bead9 ===

=== ITEM id=cf17870a394f3dba ===
Gold sentences and facts:
Sentence 0: Margaret Mayo, born Lillian Elizabeth Slatten (November 19, 1882 in Brownsville, Illinois – February 25, 1951), was an American actress, playwright and screenwriter.
  Fact 0.0: Margaret Mayo was born Lillian Elizabeth Slatten.
  Fact 0.1: Margaret Mayo was born on November 19, 1882 in Brownsville, Illinois.
  Fact 0.2: Margaret Mayo died on February 25, 1951.
  Fact 0.3: Margaret Mayo was an American actress.
  Fact 0.4: Margaret Mayo was an American playwright.
  Fact 0.5: Margaret Mayo was an American screenwriter.
Sentence 1: WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
  Fact 1.0: WLUJ is a Christian radio station licensed to Springfield, Illinois.
  Fact 1.1: WLUJ broadcasts on 89.7 MHz FM.
  Fact 1.2: WLUJ is owned by Cornerstone Community Radio.
Sentence 2: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate. Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
  Fact 2.0: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina.
  Fact 2.1: The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818.
  Fact 2.2: The settlement's first cabin was built in 1820 by John Kelly.
  Fact 2.3: The first cabin was located at what is now the northwest corner of Second Street and Jefferson Street.
  Fact 2.4: In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities.
  Fact 2.5: Settlers from Kentucky, Virginia, and as far as North Carolina came to the city.
  Fact 2.6: By 1832, Senator Calhoun had fallen out of favor with the public.
  Fact 2.7: By 1832, the town renamed itself Springfield after Springfield, Massachusetts.
  Fact 2.8: At that time, Springfield, Massachusetts was comparable to modern-day Silicon Valley.
  Fact 2.9: Springfield, Massachusetts was known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory.
  Fact 2.10: Springfield, Massachusetts built itself up from frontier outpost to national power through ingenuity.
  Fact 2.11: Springfield, Massachusetts was an example that the newly named Springfield, Illinois, sought to emulate.
  Fact 2.12: Kaskaskia was the first capital of the Illinois Territory from its organization in 1809.
  Fact 2.13: Kaskaskia continued as the capital through statehood in 1818 and through the first year as a state in 1819.
  Fact 2.14: Vandalia was the second state capital of Illinois from 1819 to 1839.
  Fact 2.15: Springfield became the third and current capital of Illinois in 1839.
  Fact 2.16: The designation of Springfield as capital was largely due to the efforts of Abraham Lincoln and his associates.
  Fact 2.17: Abraham Lincoln and his associates were nicknamed the Long Nine.
  Fact 2.18: The Long Nine had a combined height of 54 feet (16 m).
Sentence 3: The Poor Boob is a lost 1919 American silent comedy film directed by Donald Crisp and written by Margaret Mayo, Z. Wall Covington and Gardner Hunting. The film stars Bryant Washburn, Wanda Hawley, Richard Rosson, Theodore Roberts, Raymond Hatton, and Jay Dwiggins. The film was released on March 9, 1919, by Paramount Pictures.
  Fact 3.0: The Poor Boob is a lost 1919 American silent comedy film.
  Fact 3.1: The Poor Boob was directed by Donald Crisp.
  Fact 3.2: The Poor Boob was written by Margaret Mayo, Z. Wall Covington and Gardner Hunting.
  Fact 3.3: The Poor Boob stars Bryant Washburn, Wanda Hawley, Richard Rosson, Theodore Roberts, Raymond Hatton, and Jay Dwiggins.
  Fact 3.4: The Poor Boob was released on March 9, 1919.
  Fact 3.5: The Poor Boob was released by Paramount Pictures.

Retrieved items:
<item 1>
WJLU
WJLU is a Christian radio station broadcasting on 89.7 FM, licensed to New Smyrna Beach, Florida, and serving Daytona Beach, Florida, New Smyrna Beach, Florida,
and Deltona, Florida. The station's format consists of Christian contemporary music and Christian talk and teaching. WJLU's programming is also heard on sister
station WJLH 90.3 in Flagler Beach, Florida, and is heard locally on translators in Daytona Beach, Florida, DeLand, Florida, and Deltona, Florida. The station
began broadcasting on October 7, 1989, and had an ERP of 1,000 watts at 200 feet.
</item 1>

<item 2>
WLUJ
WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
</item 2>

<item 3>
WJYM
WJYM is an American radio station licensed to broadcast from Bowling Green, Ohio. Its studios and transmitter are located in Lime City near Perrysburg, and the
station serves the Toledo metropolitan area.
</item 3>

<item 4>
Springfield, Illinois
Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by
trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the
northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading
opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the
public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon
Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself
up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate.
</item 4>

<item 5>
Margaret Mayo (playwright)
Margaret Mayo, born Lillian Elizabeth Slatten (November 19, 1882 in Brownsville, Illinois – February 25, 1951), was an American actress, playwright and
screenwriter.
</item 5>

<item 6>
Springfield, Illinois
Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a
state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The
designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
</item 6>

<item 7>
The Poor Boob
The Poor Boob is a lost 1919 American silent comedy film directed by Donald Crisp and written by Margaret Mayo, Z. Wall Covington and Gardner Hunting. The film
stars Bryant Washburn, Wanda Hawley, Richard Rosson, Theodore Roberts, Raymond Hatton, and Jay Dwiggins. The film was released on March 9, 1919, by Paramount
Pictures.
</item 7>

<item 8>
WWBN
WWBN (101.5 FM, "Banana 101.5"), is a radio station broadcasting rock music to Flint and The Thumb areas of Michigan. Syndicated shows on Banana include the
morning comedy program "The Free Beer and Hot Wings Show", and music programs "Loudwire Nights with Toni Gonzalez " and "Hard Drive with Lou Brutus". It is also
the home of the weekly coach's show of the Ontario Hockey League's Flint Firebirds. It is owned by Townsquare Media and is a member of the Michigan Association
of Broadcasters.
</item 8>

<item 9>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 9>

<item 10>
Margaret McWade
Two years after performing in her last movie, Margaret McWade died on April 1, 1956, in Los Angeles at the age of 83. She was buried in her hometown of Chicago,
Illinois, in the Rosehill Cemetery.
</item 10>
=== END ITEM id=cf17870a394f3dba ===

=== ITEM id=68285a50d0abe209 ===
Gold sentences and facts:
Sentence 0: The name Vatican city was first used in the Lateran Treaty, signed on 11 February 1929, which established the modern city - state. The name is taken from Vatican Hill, the geographic location of the state. ``Vatican ''is derived from the name of an Etruscan settlement, Vatica or Vaticum meaning garden, located in the general area the Romans called vaticanus ager,`` Vatican territory''.
  Fact 0.0: The name "Vatican city" was first used in the Lateran Treaty, signed on 11 February 1929.
  Fact 0.1: The Lateran Treaty established the modern city-state.
  Fact 0.2: The name "Vatican city" is taken from Vatican Hill, the geographic location of the state.
  Fact 0.3: "Vatican" is derived from the name of an Etruscan settlement, Vatica or Vaticum, meaning garden.
  Fact 0.4: The Etruscan settlement Vatica or Vaticum was located in the general area the Romans called vaticanus ager, "Vatican territory."
Sentence 1: The Papal Basilica of St. Peter in the Vatican (Italian: Basilica Papale di San Pietro in Vaticano), or simply St. Peter's Basilica (Latin: Basilica Sancti Petri), is an Italian Renaissance church in Vatican City, the papal enclave within the city of Rome.
  Fact 1.0: The Papal Basilica of St. Peter in the Vatican is also called simply St. Peter's Basilica.
  Fact 1.1: The Papal Basilica of St. Peter in the Vatican has the Italian name Basilica Papale di San Pietro in Vaticano.
  Fact 1.2: The Papal Basilica of St. Peter in the Vatican has the Latin name Basilica Sancti Petri.
  Fact 1.3: The Papal Basilica of St. Peter in the Vatican is an Italian Renaissance church.
  Fact 1.4: The Papal Basilica of St. Peter in the Vatican is in Vatican City.
  Fact 1.5: Vatican City is the papal enclave within the city of Rome.
Sentence 2: San Pietro in Ciel d'Oro (Italian for "Saint Peter in Golden Sky") is a Roman Catholic basilica (and a former cathedral) of the Augustinians in Pavia, Italy, in the Lombardy region. Its name refers to the mosaics of gold leaf behind glass tesserae that decorates the ceiling of the apse. The plain exterior is of brick, with sandstone quoins and window framing. The paving of the church floor is now lower than the modern street level of Piazza San Pietro in Ciel d'Oro, which lies before its façade.
  Fact 2.0: San Pietro in Ciel d'Oro is a Roman Catholic basilica.
  Fact 2.1: San Pietro in Ciel d'Oro is a former cathedral.
  Fact 2.2: San Pietro in Ciel d'Oro is a basilica of the Augustinians.
  Fact 2.3: San Pietro in Ciel d'Oro is in Pavia, Italy, in the Lombardy region.
  Fact 2.4: The name San Pietro in Ciel d'Oro (Italian for "Saint Peter in Golden Sky") refers to the mosaics of gold leaf behind glass tesserae that decorate the ceiling of the apse.
  Fact 2.5: The exterior of San Pietro in Ciel d'Oro is plain and of brick, with sandstone quoins and window framing.
  Fact 2.6: The paving of the church floor of San Pietro in Ciel d'Oro is now lower than the modern street level of Piazza San Pietro in Ciel d'Oro.
  Fact 2.7: Piazza San Pietro in Ciel d'Oro lies before the façade of San Pietro in Ciel d'Oro.

Retrieved items:
<item 1>
Governor of Vatican City
The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of
the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued
by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
</item 1>

<item 2>
San Pietro in Montorio
The Church of San Pietro in Montorio was built on the site of an earlier 9th-century church dedicated to Saint Peter on Rome's Janiculum hill. It serves as a
shrine, marking the supposed site of St. Peter's crucifixion.
</item 2>

<item 3>
St. Peter's Basilica
The Papal Basilica of St. Peter in the Vatican (Italian: Basilica Papale di San Pietro in Vaticano), or simply St. Peter's Basilica (Latin: Basilica Sancti
Petri), is an Italian Renaissance church in Vatican City, the papal enclave within the city of Rome.
</item 3>

<item 4>
Old St. Peter's Basilica
St. Peter's Basilica Basilica Sancti Petri 19th - century drawing of St. Peter's Basilica as it is thought to have looked around 1450. The Vatican Obelisk is on
the left, still standing on the spot where it was erected on the orders of the Emperor Caligula in 37 A.D. Basic information Geographic coordinates 41 ° 54 ′ 8
''N 12 ° 27 ′ 12'' E ﻿ / ﻿ 41.90222 ° N 12.45333 ° E ﻿ / 41.90222; 12.45333 Coordinates: 41 ° 54 ′ 8 ''N 12 ° 27 ′ 12'' E ﻿ / ﻿ 41.90222 ° N 12.45333 ° E ﻿ /
41.90222; 12.45333 Affiliation Roman Catholic Country Papal States Year consecrated c. 360 Ecclesiastical or organizational status Major basilica Architectural
description Architectural style Ancient Roman architecture Groundbreaking 326 - 333 (326 - 333) Completed c. 360 (c. 360)
</item 4>

<item 5>
San Pietro in Ciel d'Oro
San Pietro in Ciel d'Oro (Italian for "Saint Peter in Golden Sky") is a Roman Catholic basilica (and a former cathedral) of the Augustinians in Pavia, Italy, in
the Lombardy region. Its name refers to the mosaics of gold leaf behind glass tesserae that decorates the ceiling of the apse. The plain exterior is of brick,
with sandstone quoins and window framing. The paving of the church floor is now lower than the modern street level of Piazza San Pietro in Ciel d'Oro, which
lies before its façade.
</item 5>

<item 6>
San Pietro, Modena
The Monastery and Church of San Pietro (St Peter) is a building complex located on Via San Pietro in central Modena, Italy. The site still hosts an active
Benedictine monastery, and the temple now serves as a parish church.
</item 6>

<item 7>
St. Peter's Basilica
Old St. Peter's Basilica was the 4th - century church begun by the Emperor Constantine the Great between 319 and 333 AD. It was of typical basilical form, a
wide nave and two aisles on each side and an apsidal end, with the addition of a transept or bema, giving the building the shape of a tau cross. It was over
103.6 metres (340 ft) long, and the entrance was preceded by a large colonnaded atrium. This church had been built over the small shrine believed to mark the
burial place of St. Peter. It contained a very large number of burials and memorials, including those of most of the popes from St. Peter to the 15th century.
Like all of the earliest churches in Rome, both this church and its successor had the entrance to the east and the apse at the west end of the building. Since
the construction of the current basilica, the name Old St. Peter's Basilica has been used for its predecessor to distinguish the two buildings.
</item 7>

<item 8>
San Pietro a Ovile, Siena
San Pietro a Ovile is a medieval Roman Catholic church located in Via del Giglio in Siena, Region of Tuscany, Italy.
</item 8>

<item 9>
Vatican City
The name Vatican city was first used in the Lateran Treaty, signed on 11 February 1929, which established the modern city - state. The name is taken from
Vatican Hill, the geographic location of the state. ``Vatican ''is derived from the name of an Etruscan settlement, Vatica or Vaticum meaning garden, located in
the general area the Romans called vaticanus ager,`` Vatican territory''.
</item 9>

<item 10>
Flag of Vatican City
The flag of Vatican City was adopted on June 7, 1929, the year Pope Pius XI signed the Lateran Treaty with Italy, creating a new independent state governed by
the Holy See. The Vatican flag is modeled on the 1808 yellow and white flag of the earlier Papal States, to which a papal tiara and keys were later added. The
Vatican (and the Holy See) also refer to it, interchangeably, as the flag of the Holy See.
</item 10>
=== END ITEM id=68285a50d0abe209 ===
