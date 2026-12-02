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

=== ITEM id=4d2d5c6bd36e3bd1 ===
Gold sentences and facts:
Sentence 0: `` A Whiter Shade of Pale '' is the debut single by the British rock band Procol Harum , released 12 May 1967 . The single reached number one in the UK Singles Chart on 8 June 1967 and stayed there for six weeks . Without much promotion , it reached number 5 on the Bilboard pop chart in the United States . One of the anthems of the 1967 Summer of Love , it is one of fewer than 30 singles to have sold over 10 million copies worldwide .
  Fact 0.0: "A Whiter Shade of Pale" is the debut single by the British rock band Procol Harum.
  Fact 0.1: "A Whiter Shade of Pale" was released on 12 May 1967.
  Fact 0.2: "A Whiter Shade of Pale" reached number one in the UK Singles Chart on 8 June 1967.
  Fact 0.3: "A Whiter Shade of Pale" stayed at number one in the UK Singles Chart for six weeks.
  Fact 0.4: Without much promotion, "A Whiter Shade of Pale" reached number 5 on the Billboard pop chart in the United States.
  Fact 0.5: "A Whiter Shade of Pale" is one of the anthems of the 1967 Summer of Love.
  Fact 0.6: "A Whiter Shade of Pale" is one of fewer than 30 singles to have sold over 10 million copies worldwide.

Retrieved items:
<item 1>
A Whiter Shade of Pale
They also pointed out that there were no time limits to copyright claims under English law . The right to future royalties was therefore returned to Fisher .
Both the musicological basis of the judgment and its effect on the rights of musicians who contribute composition to future works have drawn some attention in
the music world . Chart performance ( edit ) Weekly singles charts ( edit ) Chart ( 1967 ) Peak position Australia Go - Set Austria Belgium Canada RPM Top
Singles Canada RPM Adult Contemporary France Germany Ireland Italy New Zealand ( Listener ) Norway Poland Spain United Kingdom United States 5 Chart ( 1972 )
Peak position Netherlands ( Single Top 100 ) Year - end charts ( edit ) Chart ( 1967 ) Ranking Australia 14 Canada 27 United States 38 Chart ( 1972 ) Ranking
Netherlands ( Single Top 100 ) 18 Annie Lennox version ( edit ) `` A Whiter Shade of Pale '' Single by Annie Lennox from the album Medusa B - side `` Heaven ''
`` ( I 'm Always Touched By Your ) Presence , Dear '' Released May 1995 Format CD single Length 5 : 15 Label Arista Songwriter ( s ) Gary Brooker , Matthew
Fisher ,
</item 1>

<item 2>
A Whiter Shade of Pale
live video from Eagle Rock Entertainment 's official channel on YouTube `` A Whiter Shade of Pale '' Scopitone film on YouTube Preceded by `` Silence is Golden
'' by The Tremeloes UK Singles Chart number one single 8 June 1967 -- 18 July 1967 ( six weeks ) Succeeded by `` All You Need Is Love '' by The Beatles Preceded
by `` Black Velvet Band '' by Johnny McEvoy Ireland 1967 number one single 22 June 1967 -- 19 July 1967 ( five weeks ) Succeeded by `` Black Velvet Band '' by
Johnny McEvoy Preceded by `` This is My Song '' by Petula Clark Australia 1967 number one single 8 July 1967 -- 28 July 1967 ( three weeks ) Succeeded by `` All
You Need is Love / Baby ,
</item 2>

<item 3>
A Whiter Shade of Pale
You 're a Rich Man '' by The Beatles Procol Harum Gary Brooker Geoff Dunn Matt Pegg Josh Phillips Geoff Whitehorn Dave Ball Graham Broad Dave Bronze Pete Brown
Mark Brzezicki Alan Cartwright Chris Copping Matthew Fisher Mick Grabham Bobby Harrison David Knights Dee Murray Keith Reid Tim Renwick Ray Royer Don Snow Peter
Solley Henry Spinetti Jerry Stevenson Robin Trower Ian Wallace B.J.
</item 3>

<item 4>
A Whiter Shade of Pale
`` A Whiter Shade of Pale '' has continued to receive critical acclaim . Along with Queen 's `` Bohemian Rhapsody '' , `` A Whiter Shade of Pale '' was jointly
recognised as `` The Best British Pop Single 1952 -- 1977 '' at the BRIT Awards , part of Elizabeth II 's Silver Jubilee . In 1998 the song was inducted into
the Grammy Hall of Fame . In 2004 , it appeared at number 57 on Rolling Stone magazine 's list of the `` 500 Greatest Songs of All Time '' . British TV station
Channel 4 placed the song at number 19 in its chart of `` The 100 Greatest No. 1 Singles '' . In 2018 , the song was inducted into the Rock and Roll Hall of
Fame in a new category for singles . Promotional films ( edit ) One of the clips for the song was filmed at Witley Court , part of which was gutted by fire in
1937 . The first promotional clip for `` A Whiter Shade of Pale '' was shot in the ruins of Witley Court in Worcestershire , England .
</item 4>

<item 5>
A Whiter Shade of Pale
Jump up ^ Beckerman , Jim ( 21 March 2015 ) . `` ' Walk Away Renee ' collaborator Michael Brown of Englewood Cliffs , dies at 65 '' . The Record . Archived from
the original on 9 August 2016 . CS1 maint : BOT : original - url status unknown ( link ) Jump up ^ `` EveryHit.com '' . everyHit.com . Retrieved 21 February
2012 . Jump up ^ Whitburn , Joel ( 2006 ) . The Billboard Book of Top 40 Hits . Billboard Books . Jump up ^ `` Procul Harum Signer Gary Brooker Wins A Whiter
Shade of Pale Royalty Court Battle '' . The Mirror . Retrieved 30 October 2012 . Jump up ^ `` Show 49 - The British are Coming ! The British are Coming ! : With
an emphasis on Donovan , the Bee Gees and the Who . ( Part 6 ) : UNT Digital Library '' . Digital.library.unt.edu. 5 August 2011 . Retrieved 21 February 2012 .
</item 5>

<item 6>
A Whiter Shade of Pale
Contents ( hide ) 1 Recording and personnel 2 Lyrics 3 Composition 4 Release and reception 5 Promotional films 6 Authorship lawsuit 7 Chart performance 7.1
Weekly singles charts 7.2 Year - end charts 8 Annie Lennox version 8.1 Charts 9 References 10 Sources 11 External links Recording and personnel ( edit ) The
song was performed and recorded at Olympic Sound Studios in London , England , with Gary Brooker providing the vocals and piano , Matthew Fisher on a Hammond M
- 102 organ , David Knights on bass and Ray Royer on guitar . Drums were by session drummer Bill Eyden . A few days later , the song was re-recorded with the
band 's then newly recruited drummer Bobby Harrison , but that version was discarded , and one of the original mono recordings was chosen for release . Producer
for the record was Denny Cordell , and Keith Grant was the sound engineer . The song was included on the US release of the Procol Harum album , in September
1967 , but not on the later UK version . Lyrics ( edit ) Reid got the title and starting point for the song at a party .
</item 6>

<item 7>
A Whiter Shade of Pale
ISBN 978 - 1 - 4549 - 2052 - 6 . External links ( edit ) Lyrics of this song at MetroLyrics A Whiter Shade of Pale : authorised lyrics of all four verses ``
Procol Harum : The ultimate tale of A Whiter Shade Of Pale '' , article on the song 's 40th anniversary , from Classic Rock magazine Bill Eyden Obituary Procol
Harum -- A Whiter Shade Of Pale ,
</item 7>

<item 8>
A Whiter Shade of Pale
ISBN 978 - 0 - 19 - 280650 - 5 . Jump up ^ `` ' A Whiter shade of pale ' in common parlance '' . Retrieved 23 June 2009 . Jump up ^ `` The Snowclones Database
'' . Archived from the original on 22 June 2009 . Retrieved 29 June 2009 . Jump up ^ Pullum , Geoffrey K ; Liberman , Mark ( 2006 ) . Far from the Madding
Gerund and Other Dispatches from the Language Log . Wilsonville , Or. : William , James & Co . ISBN 978 - 1 - 59028 - 055 - 3 . Jump up ^ Moore , A. , speaking
on BBC Radio 4 programme , Soul Music , 11 April 2018 . http://www.bbc.co.uk/programmes/p063z3s5 Jump up ^ Stoppard , T. ( 1982 , p. 74 ) The Real Thing .
London , Faber and Faber .
</item 8>

<item 9>
A Whiter Shade of Pale
5 August 2011 . Retrieved 21 February 2012 . Jump up ^ `` Whiter Shade ' most played ' song '' . BBC News . 13 April 2009 . Retrieved 21 February 2012 . Jump up
^ `` Procol Harum Shades Rivals in UK Survey '' . Retrieved 21 February 2012 . Jump up ^ The BRITs 1977 `` . Brits.co.uk . Retrieved 20 October 2012 . Jump up ^
Grammy Hall of Fame Award Grammy.org Retrieved 30 October 2012 . Jump up ^ `` A Whiter Shade of Pale Versions -- Martin 's Collection '' . Retrieved 21 February
2012 . Jump up ^ `` A Whiter Shade of Pale Versions -- Martin 's Collection ( archive ) '' . Archived from the original on 15 October 2004 . Retrieved 9
November 2017 . CS1 maint : BOT : original - url status unknown ( link ) Jump up ^ `` Cover versions of Procol Harum songs '' . Retrieved 9 November 2017 .
</item 9>

<item 10>
A Whiter Shade of Pale
One of the anthems of the 1967 Summer of Love , it is one of fewer than 30 singles to have sold over 10 million copies worldwide . With its Bach - derived
instrumental melody , soulful vocals , and unusual lyrics -- by the song 's co-authors Gary Brooker , Keith Reid and Matthew Fisher -- `` A Whiter Shade of Pale
'' reached No. 1 in several countries when released in 1967 . In the years since , it has become an enduring classic . It was the most played song in the last
75 years in public places in the UK ( as of 2009 ) , and the United Kingdom performing rights group Phonographic Performance Limited in 2004 recognised it as
the most - played record by British broadcasting of the past 70 years . Also in 2004 , Rolling Stone placed `` A Whiter Shade of Pale '' 57th on its list of the
500 Greatest Songs of All Time . In 1977 , the song was named joint winner ( along with Queen 's `` Bohemian Rhapsody '' ) of `` The Best British Pop Single
1952 -- 1977 '' at the Brit Awards .
</item 10>

<item 11>
A Whiter Shade of Pale
Compilation albums Super Hits The Greatest Hits The Ultimate Box Tops The Best of the Box Tops - Soul Deep Songs `` The Letter '' `` A Whiter Shade of Pale ''
`` Neon Rainbow '' `` Cry Like a Baby '' `` You Keep Me Hangin ' On '' Related articles Big Star Bell Records Sundazed Records Retrieved from ``
https://en.wikipedia.org/w/index.php?title=A_Whiter_Shade_of_Pale&oldid=838173310 '' Categories : Procol Harum songs 1967 singles Brit Award for British Single
Debut singles UK Singles Chart number - one singles Number - one singles in Germany Number - one singles in Australia Number - one singles in New Zealand Irish
Singles Chart number - one singles Deram Records singles Arista Records singles Songs with lyrics by Keith Reid Song recordings produced by Denny Cordell Shorty
Long songs Annie Lennox songs R.B. Greaves songs The Box Tops songs Songs written by Gary Brooker Proto - prog songs Hidden categories : CS1 maint : BOT :
original - url status unknown CS1 Dutch - language sources ( nl ) Articles with hAudio microformats All articles with unsourced statements Articles with
unsourced statements from July 2017 Singlechart usages for Flanders Singlechart
</item 11>

<item 12>
A Whiter Shade of Pale
In two weeks it reached number 1 , where it stayed for six weeks . Writing in 2005 , Jim Irvin of Mojo said that its arrival at number 1 on 8 June 1967 , on the
same day that the Beatles ' Sgt . Pepper 's Lonely Hearts Club Band topped the national albums chart , marked the start of the Summer of Love in Britain .
According to music journalist and author Harvey Kubernik , in the context of the Summer of Love , `` A Whiter Shade of Pale '' was the `` one song ( that )
stood above all others , its Everest - like status conferred by no less than John Lennon and Paul McCartney , who were enthralled by the Chaucerian wordplay and
heavenly Baroque accompaniment '' . Kubernik also writes that , amid the search for higher consciousness during the flower power era , the song `` galvanised a
congregation of disaffected youth dismissive of traditional religion but anxious to achieve spiritual salvation '' .
</item 12>

<item 13>
A Whiter Shade of Pale
page was last edited on 25 April 2018 , at 11 : 05 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply
. By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a
non-profit organization . About Wikipedia
</item 13>

<item 14>
A Whiter Shade of Pale
Black - and - white footage of the performance has been shown online . The song represents 1967 on the 2004 DVD release Top of the Pops 40th Anniversary 1964 --
2004 . There was also a film shot as part of Joel Gallen 's Deja - View music video series . Originally airing on various networks in late 1985 through 1986 ,
this video starred Harry Dean Stanton and Bernie Taupin , but featured no member of the band . It has also aired on VH1 Classic , and has recently surfaced
online . Authorship lawsuit ( edit ) In 2005 , former Procol Harum organist Matthew Fisher filed suit in the High Court against Gary Brooker and his publisher ,
claiming that he co-wrote the music for the song . Fisher won the case on 20 December 2006 but was awarded 40 % of the composers ' share of the music copyright
, rather than the 50 % he was seeking and was not granted royalties for the period before 2005 .
</item 14>

<item 15>
A Whiter Shade of Pale
A Whiter Shade of Pale - wikipedia A Whiter Shade of Pale Jump to : navigation , search `` A Whiter Shade of Pale '' A-side label of the UK vinyl single Single
by Procol Harum from the album Procol Harum B - side `` Lime Street Blues '' Released 12 May 1967 Format 7 - inch record Recorded Olympic Sound Studios , London
Genre Baroque pop Length 4 : 03 Label Deram Songwriter ( s ) Gary Brooker , Keith Reid , Matthew Fisher Producer ( s ) Denny Cordell Procol Harum singles
chronology `` A Whiter Shade of Pale '' ( 1967 ) `` Homburg '' ( 1967 ) `` A Whiter Shade of Pale '' ( 1967 ) `` Homburg '' ( 1967 ) `` A Whiter Shade of Pale
'' is the debut single by the British rock band Procol Harum , released 12 May 1967 . The single reached number one in the UK Singles Chart on 8 June 1967 and
stayed there for six weeks . Without much promotion , it reached number 5 on the Bilboard pop chart in the United States .
</item 15>

<item 16>
A Whiter Shade of Pale
Matthew Fisher , Keith Reid Producer ( s ) Stephen Lipson Annie Lennox singles chronology `` No More `` I Love You 's '' '' ( 1995 ) `` A Whiter Shade of Pale
'' ( 1995 ) `` Waiting in Vain '' ( 1995 ) `` No More `` I Love You 's '' '' ( 1995 ) `` A Whiter Shade of Pale '' ( 1995 ) `` Waiting in Vain '' ( 1995 ) `` A
Whiter Shade of Pale '' was covered by Annie Lennox for her 1995 album Medusa . It was released as the second single in May 1995 and became a top - forty hit in
Europe and Canada .
</item 16>

<item 17>
A Whiter Shade of Pale
In 1998 the song was inducted into the Grammy Hall of Fame . More than 1000 recorded cover versions by other artists are known . The song has been included in
many music compilations over the decades and has also been used in the soundtracks of numerous films , including The Big Chill , Purple Haze , Breaking the
Waves , The Boat That Rocked , Martin Scorsese 's segment of New York Stories , Stonewall , Oblivion and Ken Burns and Lynn Novick 's documentary series The
Vietnam War . Cover versions of the song have also been featured in many films , for example , by King Curtis in Withnail and I and by Annie Lennox in The Net .
The original writing credits were for Brooker and Reid only . On 30 July 2009 , Matthew Fisher won co-writing credit for the music in a unanimous ruling from
the Law Lords .
</item 17>

<item 18>
A Whiter Shade of Pale
In his 1981 article on the musical and societal developments of 1967 , for The History of Rock , sociomusicologist Simon Frith described `` A Whiter Shade of
Pale '' as the year 's `` most distinctive single '' , through its combination of `` white soul vocal and a Bach organ exercise '' and enigmatic lyrics that ``
hinted at a vital secret open only to people in the right , drug - determined , state of mind '' . In the United States , the single reached number 5 on the
Billboard Hot 100 and sold over 1 million copies . It also peaked at number 22 on the soul charts there . In the Netherlands , the song entered the chart at
number 1 in June 1967 and again reached number 1 in July 1972 . A May 1972 re-release on Fly Records stayed in the UK charts for a total of 12 weeks and peaked
at number 13 . `` A Whiter Shade of Pale '' has continued to receive critical acclaim .
</item 18>

<item 19>
A Whiter Shade of Pale
Lyrics ( edit ) Reid got the title and starting point for the song at a party . He overheard someone at the party saying to a woman , `` You 've turned a whiter
shade of pale '' , and the phrase stuck in his mind . The original lyrics had four verses , of which only two are heard on the original recording . The third
verse has been heard in live performances by Procol Harum , and more seldom also the fourth . The author of Procol Harum : Beyond the Pale , Claes Johansen ,
suggests that the song `` deals in metaphorical form with a male / female relationship which after some negotiation ends in a sexual act '' . This is supported
by Tim de Lisle in Lives of the Great Songs , who remarks that the lyrics concern a drunken seduction , which is described through references to sex as a form
of travel , usually nautical , using mythical and literary journeys . Other observers have also commented that the lyrics concern a sexual relationship .
</item 19>

<item 20>
A Whiter Shade of Pale
Its unusually allusive and referential lyrics are much more complex than most lyrics of the time ( for example , the chorus focuses on Chaucer 's `` The Miller
's Tale '' ) . Thus , this piece can be considered an early example of progressive rock . The phrase a whiter shade of pale has since gained widespread use in
the English language , noticed by several dictionaries . As such , the phrase is today often used in contexts independent of any consideration of the song . It
has also been heavily paraphrased , in forms like `` an Xer shade of Y '' , to the extent that it has been recognised as a snowclone -- a type of cliché and
phrasal template . Composition ( edit ) The song 's distinctive , Bach - inspired organ part was played on a Hammond M102 . The song is in moderate time in C
major and is characterised by the bassline moving stepwise downwards in a repeated pattern throughout . In classical music this is known as a ground bass . The
harmonic structure is identical for the organ melody , the verse and the chorus , except that the chorus finishes with a cadence .
</item 20>
=== END ITEM id=4d2d5c6bd36e3bd1 ===

=== ITEM id=dac47a522ca7d70a ===
Gold sentences and facts:
Sentence 0: Essence is a monthly magazine for African American women between the ages of 18 and 49.
  Fact 0.0: Essence is a monthly magazine.
  Fact 0.1: Essence is for African American women.
  Fact 0.2: Essence is aimed at women between the ages of 18 and 49.
Sentence 1: ALT for Damerne (meaning "All for the Ladies" in English) is a Danish language weekly women's magazine published in Copenhagen, Denmark.
  Fact 1.0: ALT for Damerne is a women's magazine.
  Fact 1.1: ALT for Damerne means 'All for the Ladies' in English.
  Fact 1.2: ALT for Damerne is written in the Danish language.
  Fact 1.3: ALT for Damerne is a weekly magazine.
  Fact 1.4: ALT for Damerne is published in Copenhagen, Denmark.

Retrieved items:
<item 1>
Makedonsko Sonce
Makedonsko Sonce (Macedonian: ; English: Macedonian Sun ) is a weekly magazine published in the Republic of Macedonia.

 The title means "Macedonian Sun", referring to the Vergina Sun, which is used in the logo of the magazine.

 It was established by Gjorgija (George) Atanasoski and the first edition was published on June 24, 1994.

 It describes its own political stance as affirming "Macedonian national values, not only on territory of Macedonia but also in the other parts of ethnic
Macedonia".
</item 1>

<item 2>
Tea Moderna (magazine)
Tea Moderna (Macedonian: Теа Модерна ) is a Macedonian woman's weekly magazine women.
</item 2>

<item 3>
Elle (magazine)
Elle is a worldwide lifestyle magazine of French origin that focuses on fashion, beauty, health, and entertainment.

 "Elle" is also the world's best-selling fashion magazine.

 It was founded by Pierre Lazareff and his wife Hélène Gordon in 1945.

 The title, in French, means "she" or "her".
</item 3>

<item 4>
Hänt Extra
Hänt Extra is a Swedish language weekly celebrity and youth magazine published by Aller Media in Stockholm, Sweden.
</item 4>

<item 5>
Lene Thiesen
Lene Thiesen (b. 1947 in Copenhagen) is the former director of the Copenhagen International Theatre (Danish: "Københavns Internationale Teater or KIT" ).

 In 1992, Thiesen was named 'Woman of the Year' by the Danish magazine "Alt for damerne".
</item 5>

<item 6>
Essence (magazine)
Essence is a monthly magazine for African American women between the ages of 18 and 49.

 It is the only magazine that focuses on reaching an audience of black women, revolves around the black woman experience, and has remained for a long period of
time.

 The magazine covers fashion, lifestyle and beauty, with an intimate girlfriend-to-girlfriend tone, and its slogan "Fierce, Fun, and Fabulous" suggests the
magazine's goal of empowering African-American women.

 The topics the magazine discusses range from celebrities, to fashion, to point-of-view pieces addressing current issues in the African-American community.

 A number of its readers engage closely and personally with the publication, and it claims to be the magazine "for and about Black women".
</item 6>

<item 7>
Alt for Damerne
ALT for Damerne (meaning "All for the Ladies" in English) is a Danish language weekly women's magazine published in Copenhagen, Denmark.
</item 7>

<item 8>
Rap-Up
Rap-Up is a magazine launched in 2001 by founder Devin Lazerine.

 The publication was originally a website devoted to hip hop, until Lazerine decided to pitch the possibility of a magazine to several publishers.

 The magazine is focused on the hip hop and R&B aspect of the music industry, and predominantly features interviews with artists, actors and other entertainers.

 Issued quarterly, the magazine's target audience was the 14 to 28 demographic, although the demographic has become older over time.
</item 8>

<item 9>
Girlfriends (magazine)
Girlfriends was a women's magazine that provided critical coverage of culture, entertainment and world events from a lesbian perspective.

 It was founded by Jacob Anderson-Minshall, Diane Anderson-Minshall and Heather Findlay.

 It also offered relationship, health and travel advice.

 Published monthly from San Francisco since 1993, it was distributed nationwide by Disticor.

 It had the same publisher as lesbian erotica magazine "On Our Backs", but distanced itself from its pornographic counterpart by refusing to carry sexual ads.

 "Girlfriends" magazine ceased publication in 2006.
</item 9>

<item 10>
Diva (magazine)
DIVA is a leading lesbian magazine in the United Kingdom, published monthly.

 It was launched in March 1994 by Millivres Ltd, under the editorship of Frances Williams and is now published by Twin Media Group, which is owned by Silke
Bader and Linda Riley.

 Silke Bader is also the publisher of Curve magazine in the USA and LOTL in Australia, and Linda Riley runs the European Diversity Awards and is the former
publisher of g3 magazine in the UK.
</item 10>

<item 11>
Essence Music Festival
The Essence Festival, known as "the party with a purpose", is an annual music festival which started in 1995 as a one-time event to celebrate the 25th
anniversary of "Essence", a magazine aimed primarily towards African-American women.

 It is the largest event celebrating African-American culture and music in the United States.

 Locally referred to as the Essence Fest, it has been held in New Orleans, Louisiana every year since 1994 except for 2006, when it was held in Houston, Texas
due to Hurricane Katrina's effect on New Orleans.

 It also held in Durban, KwaZulu-Natal in 2016.

 It features artists simultaneously performing on a main stage as well as four standing-room only superlounge stages.
</item 11>

<item 12>
Paper (magazine)
Paper, stylized as PAPER, is a New York City-based independent magazine focusing on fashion, popular culture, nightlife, music, art and film.

 Past cover models include Kim Kardashian, Demi Lovato, Katy Perry, Miley Cyrus, Prince, CL, and Jennifer Lopez.
</item 12>

<item 13>
Golf Digest
Golf Digest is a monthly golf magazine published by Condé Nast Publications in the United States.

 It is a generalist golf publication covering recreational golf and men's and women's competitive golf.

 Condé Nast Publications also publishes the more specialized "Golf for Women", "Golf World" and "Golf World Business".

 The magazine started in 1950, and was sold to The New York Times Company in 1969.

 The Times company sold their magazine division to Condé Nast in 2001.

 The headquarters of "Golf Digest" is in Des Moines, Iowa.
</item 13>

<item 14>
Esquire (magazine)
Esquire is an American men's magazine, published by the Hearst Corporation in the United States.

 Founded in 1933, it flourished during the Great Depression under the guidance of founders Arnold Gingrich, David A. Smart and Henry L. Jackson.
</item 14>

<item 15>
The Fader
The Fader (stylized as The FADER) is a New York City-based music magazine launched in 1999 by Rob Stone and Jon Cohen, covering music, style and culture.

 It was the first print publication to be released on iTunes.
</item 15>

<item 16>
SexIs
SexIs Magazine is a quarterly print publication and daily webzine devoted to sex and sexual culture, founded in 2008 by Web Merchants, parent company of sex toy
e-tailer EdenFantasys.com.

 The first print issue debuted in November 2009, distributed nationwide as an insert in "BUST magazine".

 The website publishes articles, columns, video presentations and news items daily.
</item 16>

<item 17>
Scott Poulson-Bryant
Scott Poulson-Bryant is an award-winning American journalist and author.

 One of the co-founding editors of Vibe magazine in 1992 (and the editor who gave the magazine its name), Poulson-Bryant's journalism, profiles, reviews, and
essays have appeared in such publications as the "New York Times", "the Village Voice", "Rolling Stone", "Spin", "Essence", "Ebony", and "The Source".

 He is the author of "HUNG: A Meditation on the Measure of Black Men in America" (published by Doubleday Books in 2006) and a novel called "The VIPs".
</item 17>

<item 18>
Exclaim!
Exclaim!

 is a monthly Canadian music magazine that features in-depth coverage of new music across all genres with a special focus on Canadian and cutting-edge artists.

 Content is based on the monthly print publication, which publishes 9 issues per year, distributing over 103,000 copies to over 2,600 locations across Canada.

 The magazine has an average of 361,200 monthly readers.

 Their website, exclaim.ca, has an average of 675,000 unique visitors a month.
</item 18>

<item 19>
Shape (magazine)
Shape is a monthly English language fitness magazine started by Weider Publications in 1981, founded by Christine MacIntyre (a pioneer in women's free weight
fitness) and became the number one women's fitness magazine.

 At that time, Weider Enterprises consisted primarily of the bodybuilding magazine "Muscle & Fitness".

 Joe Weider and Christine MacIntyre had differing views of how to present "Shape", Weider endorsing a less journalistic and more commercial approach to
articles, MacIntyre endorsing a more academic, doctor-based magazine.

 Weider also endorsed a sexier approach to editorial while MacIntyre endorsed a healthier look for women, eschewing sexiness in the models and the copy.

 MacIntyre largely won that battle, editing a magazine that required that every byline have an advanced medical degree, that cover models should look healthy
rather than sexy, and that sexist language be avoided.

 Christine MacIntyre was the editor-in-chief until her death in 1988.

 Tara Kraft is the current editor-in-chief.

 "Shape" found a readership based on that formula.
</item 19>

<item 20>
Hänt Bild
Hänt Bild is a celebrity magazine published in Sweden.

 The magazine was started in 2003.

 It is part of Aller Media AB.

 It is published on a weekly basis.
</item 20>
=== END ITEM id=dac47a522ca7d70a ===

=== ITEM id=0a7a21b6477a7311 ===
Gold sentences and facts:
Sentence 0: Prior to 1940 the term `` jeep '' had been used as U.S. Army slang for new recruits or vehicles , but the World War II `` jeep '' that went into production in 1941 specifically tied the name to this light military 4x4 , arguably making them the oldest four - wheel drive mass - production vehicles now known as SUVs . The Jeep became the primary light 4 - wheel - drive vehicle of the United States Army and the Allies during World War II , as well as the postwar period . The term became common worldwide in the wake of the war . Doug Stewart noted : `` The spartan , cramped , and unstintingly functional jeep became the ubiquitous World War II four - wheeled personification of Yankee ingenuity and cocky , can - do determination . ''
  Fact 0.0: Before 1940, 'jeep' had been used as U.S. Army slang for new recruits or vehicles
  Fact 0.1: The World War II 'jeep' that went into production in 1941 specifically tied the name to a light military 4x4
  Fact 0.2: The World War II jeep arguably made these vehicles the oldest four-wheel drive mass-production vehicles now known as SUVs
  Fact 0.3: The Jeep became the primary light four-wheel-drive vehicle of the United States Army during World War II
  Fact 0.4: The Jeep became the primary light four-wheel-drive vehicle of the Allies during World War II
  Fact 0.5: The Jeep was the primary light four-wheel-drive vehicle of the United States Army and the Allies in the postwar period
  Fact 0.6: The term 'jeep' became common worldwide in the wake of the war
  Fact 0.7: Doug Stewart noted that the spartan, cramped, and unstintingly functional jeep became the ubiquitous World War II four-wheeled personification of Yankee ingenuity and cocky, can-do determination
Sentence 1: At least two Jeep models ( the CJ - 5 and the SJ Wagoneer ) enjoyed extraordinary three - decade production runs of a single body generation . Jeeps have since the war inspired a number of other light utility vehicles , such as the Land Rover . Many Jeep variants serving similar military and civilian roles have since been designed in other nations . In lowercase the term `` jeep '' continues to be used as a generic term for vehicles inspired by the Jeep that are suitable for use on rough terrain .
  Fact 1.0: At least two Jeep models, the CJ-5 and the SJ Wagoneer, enjoyed extraordinary three-decade production runs
  Fact 1.1: The CJ-5 and the SJ Wagoneer each had a production run of a single body generation
  Fact 1.2: Jeeps have inspired a number of other light utility vehicles since the war, such as the Land Rover
  Fact 1.3: Many Jeep variants serving similar military and civilian roles have since been designed in other nations
  Fact 1.4: In lowercase, the term 'jeep' continues to be used as a generic term
  Fact 1.5: The generic term 'jeep' refers to vehicles inspired by the Jeep that are suitable for use on rough terrain
Sentence 2: Jeep 's current product range consists solely of sport utility vehicles and off - road vehicles , but has also included pickup trucks in the past . Some of Jeep 's vehicles , such as the Grand Cherokee and the Wagoneer , reach into the luxury segment . Jeep sold 1.4 million SUVs globally in 2016 , up from 500,000 in 2008 , two - thirds of which in North America , and was Fiat - Chrysler 's best selling brand in the U.S. during the first half of 2017 . In the U.S. alone , over 2400 dealerships hold franchise rights to sell Jeep - branded vehicles , and if Jeep were spun off into a separate company , it is estimated to be worth between $22 and $33.5 billion -- slightly more than all of FCA ( US ) .
  Fact 2.0: Jeep's current product range consists solely of sport utility vehicles and off-road vehicles
  Fact 2.1: Jeep's product range has also included pickup trucks in the past
  Fact 2.2: Some of Jeep's vehicles, such as the Grand Cherokee and the Wagoneer, reach into the luxury segment
  Fact 2.3: Jeep sold 1.4 million SUVs globally in 2016
  Fact 2.4: Jeep sold 500,000 SUVs globally in 2008
  Fact 2.5: Two-thirds of the 1.4 million SUVs Jeep sold globally in 2016 were sold in North America
  Fact 2.6: Jeep was Fiat-Chrysler's best selling brand in the U.S. during the first half of 2017
  Fact 2.7: In the U.S. alone, over 2400 dealerships hold franchise rights to sell Jeep-branded vehicles
  Fact 2.8: If Jeep were spun off into a separate company, it is estimated to be worth between $22 and $33.5 billion
  Fact 2.9: That estimated value is slightly more than all of FCA (US)

Retrieved items:
<item 1>
Jeep originated in World War II, when Bantam, Ford and Willys developed military 4×4s; Willys’ MB became the standard vehicle, and civilian production began in
Toledo in 1945. Its ownership passed through Willys, Kaiser, AMC and Chrysler to Fiat Chrysler. Known for off-road capability, Jeep evolved from CJ and military
models into SUVs, trucks and vans sold worldwide. Its extensive history includes Wrangler, Cherokee, Wagoneer and Grand Cherokee lines
</item 1>

<item 2>
Jeep
Please consider summarizing the material while citing sources as needed . ( April 2018 ) 1944 CJ - 1 prototype 1949 Alcoa Aluminum - bodied Jeepster Coupe (
prototype ) 1949 / 1950 X-98 prototype ; with flat fenders , but a rounded hood and grille like the CJ - 5 , it may have been the first F - head - powered Jeep
1950 CJ - 4 prototype 1950 CJ - 4 M prototype 1950 CJ - 4 MA prototype 1952 CJ Coiler : experimental design for an all independent suspension , with portal -
hub swing - axles and coil - springs 1958 DJ - 3A Pickup : Prototype pickup truck version of the DJ - 3A 1958 Jeep Creep : prototype utility vehicle ; several
versions built for tests , including a Postal rig and an aircraft tug 1959 Jeep J - 100 Malibu and Berkeley : Later developed into the Wagoneer 1960 Jeep Wide -
Trac : Concept for developing a low - cost vehicle for third - world countries 1962 The Brazilian Jeepster ( prototype ) 1963 Jeep XM - 200 : J200 based concept
for developing a
</item 2>

<item 3>
Jeep
windowless hardtop 2014 Jeep Wrangler Level Red 2014 Jeep Cherokee Dakar 2014 Jeep Wrangler MOJO 2015 Jeep Chief 2015 Jeep Wrangler Africa 2015 Jeep Wrangler
Red Rock Responder 2015 Jeep Staff Car : a tribute to Jeep 's military history starting with WWII Current models The Jeep brand currently produces five models ,
but 8 vehicles are under the brand name or use the Jeep logo : Jeep Renegade BU : Subcompact Sport Utility Vehicle Jeep Wrangler JK : Standard wheelbase Compact
Sport utility vehicle , 2 - door version JK Unlimited : Long wheelbase Mid-Size sport utility vehicle , 4 - door version J8 : Mid-Size military sport utility
vehicle ; Produced by AIL , AAV , and AEV . TJL : Compact pickup truck , 2 - door version ; Produced by AAV .
</item 3>

<item 4>
Jeep
It is reported that there are between 600 and 1,500 such outlets in China , vastly outnumbering the number of Jeep auto dealers in the country . In April 2012
Jeep signed a shirt sponsorship deal worth € 35m ( $45 m ) with Italian football club Juventus . In August 2014 Jeep signed a sponsorship deal with Greek
football club AEK Athens F.C. . See also AMC and Jeep transmissions Criticism of sport utility vehicles Jeep four - wheel - drive systems Jeep Jamboree : Off
Road Adventure , a video game based on the then - current Jeep Wrangler YJ model Jeep Thrills Jeep parade Jeep trail Jeepney List of automobile manufacturers of
the United States References Inline ^ Jump up to : Statham , Steve ( 2002 ) . Jeep Color History . MBI Publishing . pp. 26 -- 27 . ISBN 978 - 0 - 7603 - 0636 -
9 . Retrieved 28 October 2010 . Jump up ^ `` Chrysler 8 - K / A SEC filing '' ( PDF ) . secdatabase.com. 3 December 2012 .
</item 4>

<item 5>
Jeep
With its solid axles and open top , the Wrangler has been called the Jeep model that is as central to the brand 's identity as the rear - engined 911 is to
Porsche . At least two Jeep models ( the CJ - 5 and the SJ Wagoneer ) enjoyed extraordinary three - decade production runs of a single body generation . Jeeps
have since the war inspired a number of other light utility vehicles , such as the Land Rover . Many Jeep variants serving similar military and civilian roles
have since been designed in other nations . In lowercase the term `` jeep '' continues to be used as a generic term for vehicles inspired by the Jeep that are
suitable for use on rough terrain . Contents ( hide ) 1 World War II Jeeps 1.1 Development -- 1 . Bantam Reconnaissance Car 1.2 Development -- 2 . Enter Willys
and Ford 1.3 Full production -- Willys MB and Ford GPW 2 Post-war military Jeeps 2.1 CJ - V35 / U 2.2 M715 3 Jeep etymology 4 Brand , trademarks and image 4.1
Off - road abilities 5 Company history and ownership 5.
</item 5>

<item 6>
Jeep’s concept history spans experimental 4x4s, production previews, and heritage-inspired designs. Early studies included the 1963 low-cost XM-200,
Renault-based Model H, Corvair-powered Jeepvair, and 1971 Cowboy. The Cherokee Targa became the Freedom show car; Concept 1 evolved into the Grand Cherokee,
while the Rubicon Wrangler and Comanche Thunderchief later reached production. Later concepts included the 2005 Gladiator, 2010 military
</item 6>

<item 7>
Jeep
Jeep - wikipedia Jeep Jump to : navigation , search This article is about the U.S. motor manufacturing company . For the original World War II Jeep , see Willys
MB . For other uses , see Jeep ( disambiguation ) . Jeep Type Division Industry Automotive Founded 1943 trademark application 1945 first civilian Jeep launched
Headquarters Toledo , Ohio , U.S. Area served Worldwide Key people Michael Manley ( CEO of Jeep division ) Sergio Marchionne ( CEO of FCA US LLC ) Products
Sport utility vehicles Luxury vehicles Owner Fiat Chrysler Automobiles Parent Willys - Overland ( 1943 - 1953 ) Kaiser - Jeep ( 1953 - 1970 ) American Motors
Corporation ( 1970 - 1986 ) Chrysler ( 1987 - present ) Website jeep.com Jeep is a brand of American automobiles that is a division of FCA US LLC ( formerly
Chrysler Group , LLC ) , a wholly owned subsidiary of Fiat Chrysler Automobiles . Jeep has been a part of Chrysler since 1987 , when Chrysler acquired the Jeep
brand , along with remaining assets , from its previous owner : American Motors Corporation ( AMC ) .
</item 7>

<item 8>
Jeep
2 - door version ; produced by AEV with the Jeep logo . 2007 -- 2018 Wrangler JK 2007 -- 2009 JK Rubicon , Sahara , X 2010 JK Rubicon , Sahara , Mountain ,
Islander , and Sport Editions 2011 70th Anniversary , Call of Duty : Black Ops , Mojave , and Oscar Mike Military ( 200 made ) Editions 2011 JK - 8 Independence
-- a MOPAR JK pick - up conversion kit , mirroring the 1980s CJ - 8 Scrambler pick - up 2013 Rubicon 10th Anniversary Edition 2013 - 2017 Brute Double Cab :
Pickup truck , 4 - door version , produced by American Expedition Vehicles 2014 Willys Wheeler Edition 2017 -- Jeep Wrangler JL Grand Cherokee Main article :
Jeep Grand Cherokee 1st generation Grand Cherokee ZJ . 2008 - 2010 WK Grand Cherokee .
</item 8>

<item 9>
Jeep
Also referred to as `` any small plane , helicopter , or gadget . '' This definition is supported by the use of the term `` jeep carrier '' to refer to the Navy
's small escort carriers . Early in 1941 , Willys - Overland demonstrated the vehicle 's off - road capability by having it drive up the steps of the United
States Capitol , driven by Willys test driver Irving `` Red '' Hausmann , who had recently heard soldiers at Fort Holabird calling it a `` jeep . '' When asked
by syndicated columnist Katharine Hillyer for the Washington Daily News ( or by a bystander , according to another account ) what it was called , Hausmann
answered , `` It 's a jeep . '' Katharine Hillyer 's article was published nationally on February 19 , 1941 , and included a picture of the vehicle with the
caption : LAWMAKERS TAKE A RIDE - With Senator Meade , of New York , at the wheel , and Representative Thomas , of New Jersey , sitting beside him , one of the
Army 's new scout cars , known as `` jeeps '' or `` quads '' , climbs up the Capitol steps in a demonstration yesterday .
</item 9>

<item 10>
Jeep
Postwar military Jeeps The Jeep has been widely imitated around the world , including in France by Delahaye and by Hotchkiss et Cie ( after 1954 , Hotchkiss
manufactured Jeeps under license from Willys ) , and in Japan by Mitsubishi Motors and Toyota . The utilitarian good looks of the original Jeep have been hailed
by industrial designers and museum curators alike . The Museum of Modern Art described the Jeep as a masterpiece of functionalist design , and has periodically
exhibited the Jeep as part of its collection . Pulitzer Prize - winning war correspondent Ernie Pyle called the jeep , along with the Coleman G.I. Pocket Stove
, `` the two most important pieces of noncombat equipment ever developed . '' Jeeps became even more famous following the war , as they became available on the
surplus market . Some ads claimed to offer `` Jeeps still in the factory crate . '' This legend persisted for decades , despite the fact that Jeeps were never
shipped from the factory in crates ( although Ford did `` knock down '' Jeeps for easier shipping , which may have perpetuated the myth ) . The Jeepney is a
unique type of taxi or bus created in the Philippines .
</item 10>

<item 11>
The list covers Jeep concepts and special editions from 1997–2005, including Cherokee and Wrangler variants, design studies, and experimental vehicles. Notable
examples include the 1999 Commander’s methanol fuel-cell drivetrain, the 2000 Varsity (later produced as the Compass), the 2000 Commander Concept (later the
XK), and the 2005 Hurricane, whose four-wheel steering enabled zero-radius turns and sideways “crab” movement. Other entries include the Jeepster
</item 11>

<item 12>
Jeep
( prototype ) 1963 Jeep XM - 200 : J200 based concept for developing a low - cost vehicle for third - world countries 1965 Jeep / Renault Model H : A light 4x4
prototype based on the Renault 16 1966 FWD Concept Jeepvair : Similar to the Model H but with a Chevrolet Corvair powertrain 1970 XJ001 1970 XJ002 1971 Jeep
Cowboy : A design study using AMC 's `` compact '' automobile platform 1977 Jeep II 1979 Jeep Jeepster II 1986 Cherokee Targa : A two - door Cherokee
convertible ( later revised as Jeep Freedom show car ) 1987 Comanche Thunderchief : This vehicle was put into production later as the Comanche Eliminator 1989
Jeep Concept 1 : Evolved into the ZJ Grand Cherokee 1989 Jeep Rubicon Wrangler : This vehicle was later put in production 1990 Jeep JJ : Essentially what would
later be called the Icon 1990 Jeep Freedom : A revised Cherokee Targa 1991 Jeep Wagoneer 2000 : A large design concept 1993 Jeep Ecco 1997 Jeep Cherokee
Casablanca : A special edition of Cherokee ,
</item 12>

<item 13>
Jeep
Please consider summarizing the material while citing sources as needed . ( December 2017 ) Main article : List of Jeep vehicles Jeep CJ Main article : Jeep CJ
( Civilian Jeep ) 1982 Jeep Scrambler The CJ ( for `` Civilian Jeep '' ) series were literally the first `` Jeep '' branded vehicles produced for the civilian
public , beginning in 1945 with the CJ - 2A , followed by the CJ - 3A in 1949 and the CJ - 3B in 1953 . These early Jeeps are commonly referred to as ``
flatfenders '' because their front fenders were flat and rectangular across , like on their military forebears , the Willys MB and identical Ford GPW models .
The CJ - 4 exists only as a 1951 prototype , and is the `` missing link '' between the flat - fendered CJ - 2A and CJ - 3B and the round - fendered CJ - 5 first
introduced in 1955 .
</item 13>

<item 14>
The Wrangler, with solid axles and an open top, is central to Jeep’s identity; some models, including the CJ-5 and Wagoneer, had unusually long production runs.
Wartime Jeeps inspired the Land Rover and many later military and civilian off-road vehicles, and “jeep” became a generic term. Willys promoted its wartime
contribution, faced trademark disputes with Bantam, and began selling Civilian Jeeps in 1945; it secured the registered Jeep
</item 14>

<item 15>
Jeep
Jeep Ecco 1997 Jeep Cherokee Casablanca : A special edition of Cherokee , never produced 1997 Jeep Wrangler Ultimate Rescue : A tuned version of a regular TJ
Wrangler developed for SEMA show 1997 Fender Jeep Wrangler 1997 Jeep Dakar : A fused version of a XJ Cherokee and TJ Wrangler 1997 Jeep Icon : A design study
for the next - generation Wrangler 1999 Jeep Commander : methanol fuel cell drive train with electric motors 1999 Jeep Journey 1999 Jeep Jeepster Concept 2000
Jeep Cherokee Total Exposure 2000 Jeep Varsity : Subsequently , put into production as the Compass 2000 Jeep Commander Concept : Subsequently ,
</item 15>

<item 16>
Jeep CJ models spanned 1944–1986, from the CJ-2 through the CJ-8 Scrambler, with numerous variants, including the Tuxedo Park. Willys produced its Station Wagon
(1946–1965) and Truck (1947–1965), which shared styling and engineering; more than 300,000 wagons and variants were built as suburbanization grew. The
rear-wheel-drive Jeepster (1948–1951) shared the wagon
</item 16>

<item 17>
Jeep
Jeep 's current product range consists solely of sport utility vehicles and off - road vehicles , but has also included pickup trucks in the past . Some of Jeep
's vehicles , such as the Grand Cherokee and the Wagoneer , reach into the luxury segment . Jeep sold 1.4 million SUVs globally in 2016 , up from 500,000 in
2008 , two - thirds of which in North America , and was Fiat - Chrysler 's best selling brand in the U.S. during the first half of 2017 . In the U.S. alone ,
over 2400 dealerships hold franchise rights to sell Jeep - branded vehicles , and if Jeep were spun off into a separate company , it is estimated to be worth
between $22 and $33.5 billion -- slightly more than all of FCA ( US ) . Prior to 1940 the term `` jeep '' had been used as U.S.
</item 17>

<item 18>
Jeep concept vehicles listed include the windowless hardtop; 2014 Wrangler Level Red, Cherokee Dakar, and Wrangler MOJO; and 2015 Chief, Wrangler Africa,
Wrangler Red Rock Responder, and Staff Car—the latter honoring Jeep’s military history from WWII. Jeep reportedly produced five current models, while eight
vehicles carried the brand name or logo. Listed vehicles were the Renegade BU (subcompact SUV), Wrangler JK (two-door compact SUV), JK Unlimited
</item 18>

<item 19>
Jeep
5 Main articles : Jeep Cherokee ( XJ ) and Jeep Comanche 1984 -- 2001 XJ Cherokee 1984 -- 1990 XJ Wagoneer 1984 -- 1985 Broughwood 1984 -- 1990 Limited 1986 --
1992 Jeep Comanche ( MJ ) Jeep Wrangler 1989 Jeep Wrangler YJ Islander 1997 Jeep Wrangler TJ 2016 Jeep Wrangler JK Unlimited ( MIAS ' 16 ) Jeep Wrangler Main
article : Jeep Wrangler 1987 -- 1995 Jeep Wrangler YJ 1991 -- 1993 Renegade 1988 -- 1995 Wrangler Long -- Venezuela 1995 Wrangler Rio Grande 1997 -- 2006
Wrangler TJ 2002 TJ Se , X , Sport , Sahara models 2003 TJ Rubicon , Rubicon Tomb Raider Edition , Sahara , Sport , X , Se models , Freedom Edition 2004 -- 2006
TJ Long Wheel Base ( LJ ) Unlimited ( 15 '' Longer than a standard TJ ) Rubicon , Sport , X , Se models 2004 -- 2005 Willys Edition ( 2004 -- 1997 made ,
</item 19>

<item 20>
Jeep is an American automotive brand headquartered in Toledo, Ohio, now part of Fiat Chrysler Automobiles (FCA). Founded during World War II and trademarked in
1943, it became known for four-wheel-drive vehicles. Its ownership passed from Willys-Overland to Kaiser, AMC, Chrysler, and ultimately FCA. Today Jeep
primarily sells SUVs, including luxury models; global sales reached 1.4 million in 2016. Jeeps have also been built under license worldwide
</item 20>
=== END ITEM id=0a7a21b6477a7311 ===

=== ITEM id=80d7de63cd86954d ===
Gold sentences and facts:
Sentence 0: Urdu lyrics كشورِ حسين شاد باد ‬ پاک سرزمین شاد باد ‬ ارضِ پاکستان ! ‏ ‬ تُو نشانِ عزمِ عالی شان ‬ مرکزِ یقین شاد باد ‬ قوّتِ اُخوّتِ عوام ‬ پاک سرزمین کا نظام ‬ پائنده تابنده باد ! ‏ ‬ قوم ، ملک ، سلطنت ‬ شاد باد منزلِ مراد ‬ رہبرِ ترقّی و کمال ‬ پرچمِ ستاره و ہلال ‬ جانِ استقبال ! ‏ ‬ ترجمانِ ماضی ، شانِ حال ‬ سایۂ خدائے ذوالجلال ‬ Transliteration ( ALA - LC ) Translation ( poetical ) Translation ( literal ) Pāk sarzamīn shād bād Kishwar - i ḥasīn shād bād Tū nishān - i ʿazm - i ʿālī shān Arẓ - i Pākistān ! Markaz - i yaqīn shād bād May the holy land , stay glad ; Beautious realm , stay glad . Thou , the sign of high resolve -- O Land of Pakistan ! Citadel of faith , stay glad . Blessed be the sacred land , Happy be the bounteous realm . Thou symbol of high resolve , O Land of Pakistan ! Blessed be the citadel of faith . Pāk sarzamīn kā niz̤ām Quwwat - i Ukhuwwat - i ʿawām Qaum , mulk , salt̤anat Pāyindah tābindah bād ! Shād bād manzil - i murād Order of the holy land , Power of fraternity of the populace ; The nation , country , and domain ; Ever luminous remain ! The cherished goal , stay glad . The order of this sacred land , The might of the brotherhood of the people , May the nation , the country , and the state , Shine in glory everlasting ! Blessed be the goal of our ambition . Parcam - i sitārah o - hilāl Rahbar - i taraqqī o - kamāl Tarjumān - i māẓī , shān - i ḥāl Jān - i istiqbāl ! Sāyah - yi Khudā - yi Ẕū l - jalāl Flag with the star and crescent , The leader of progress and ascent , Dragoman of past , the pride of present ; Soul of the future ! Shadow of the God of grandeur . The flag of the crescent and star , Leads the way to progress and perfection , Interpreter of our past , glory of our present , inspiration for our future ! Shade of God , the Glorious and Mighty .
  Fact 0.0: The text gives Urdu lyrics about the Land of Pakistan.
  Fact 0.1: The text gives an ALA-LC transliteration of the Urdu lyrics.
  Fact 0.2: The text gives a poetical English translation of the lyrics.
  Fact 0.3: The text gives a literal English translation of the lyrics.
  Fact 0.4: The lyrics wish that the holy land stay glad.
  Fact 0.5: The lyrics wish that the beautiful realm stay glad.
  Fact 0.6: The lyrics describe the Land of Pakistan as the sign of high resolve.
  Fact 0.7: The lyrics describe the Land of Pakistan as the citadel of faith.
  Fact 0.8: The lyrics refer to the order of the holy land.
  Fact 0.9: The lyrics refer to the power of the brotherhood of the people.
  Fact 0.10: The lyrics wish that the nation, the country, and the state shine in everlasting glory.
  Fact 0.11: The lyrics wish that the cherished goal stay glad.
  Fact 0.12: The lyrics refer to the flag with the star and crescent.
  Fact 0.13: The lyrics describe the flag as the leader of progress and ascent.
  Fact 0.14: The lyrics describe the flag as an interpreter of the past.
  Fact 0.15: The lyrics describe the flag as the pride of the present.
  Fact 0.16: The lyrics describe the flag as the soul of the future.
  Fact 0.17: The lyrics describe the land as the shade of God, the Glorious and Mighty.

Retrieved items:
<item 1>
National Assembly of Pakistan
( 32 ) MQM ( 24 ) JI ( 4 ) PkMAP ( 3 ) ANP ( 2 ) PML -- Q ( 2 ) AJIP ( 1 ) AML ( 1 ) APML ( 1 ) BNP ( 1 ) PML -- Z ( 1 ) QWP ( 1 ) Ind ( 10 ) Elections Voting
system Mixed member majoritarian ( First past the post for most seats , 60 seats reserved for women and 10 seats reserved for religious minorities by
proportional representation ) Last election 11 May 2013 Meeting place Parliament House , Islamabad Website www.na.gov.pk The Pakistani National Assembly ( Urdu
: قومی اسمبلئ پاکستان ‬ ‎ -- Qaumī Asimbli'e Pākistān ) ; is the lower house of the bicameral Majlis - e-Shura , which also comprises the President of Pakistan
and Senate ( upper house ) . The National Assembly and the Senate both convene at Parliament House in Islamabad .
</item 1>

<item 2>
National Assembly of Pakistan
pakistani.org . Retrieved 6 June 2013 . Jump up ^ `` 14th elected National Assembly 's inaugural session today '' . The News International . 1 June 2013 .
Archived from the original on 5 June 2013 . Retrieved 6 June 2013 . External links ( edit ) Official Website of the National Assembly of Pakistan Constitution
of Pakistan Pakistan topics Basic topics Alphabetical index of topics History Ancient Stone age Soanian Mehrgarh Indus Valley Indo - Iranics Indo - Aryan
Achaemenid Greco - Bactrian Maurya Gandhara Indo - Greek Indo - Scythians Indo - Parthian Kushan Indo - Sassanid Medieval Indo - Hephthalite Kamboja Rai Dynasty
Shahi Pala Solanki Muhammad bin Qasim Ghaznavid Ghurid Mamluk Khalji Tughlaq Sayyid Lodi Timurid Modern Pre-colonial Mughal East India Company Durrani Sikh
Confederacy Sikh Empire First Anglo - Afghan War First Anglo - Sikh War Second Anglo - Sikh War Rebellion Colonial British Raj Second Anglo - Afghan War Durand
Line Third Anglo - Afghan War
</item 2>

<item 3>
Qaumi Taranah
Sāyah - yi Khudā - yi Ẕū l - jalāl Flag with the star and crescent , The leader of progress and ascent , Dragoman of past , the pride of present ; Soul of the
future ! Shadow of the God of grandeur . The flag of the crescent and star , Leads the way to progress and perfection , Interpreter of our past , glory of our
present , inspiration for our future ! Shade of God , the Glorious and Mighty . Milestones ( edit ) 1947 -- The new state of Pakistan came into being on 14
August . 1949 -- Music for the Qaumi Taranah is composed by the Pakistani musical composer , Ahmad G. Chagla ( running time : 80 seconds ) . 1952 -- Verses
written by the Pakistani poet , Hafeez Jullundhri , are selected from amongst 723 entries .
</item 3>

<item 4>
National Assembly of Pakistan
- Sikh War Rebellion Colonial British Raj Second Anglo - Afghan War Durand Line Third Anglo - Afghan War Aligarh Movement Hindi -- Urdu controversy Pakistan
Movement Muslim League Two nation theory Jinnah 's 14 Points Lahore Resolution Direct Action Day Partition Independence Dominion Dominion of Pakistan Princely
states 1947 War Liaquat -- Nehru Pact Baghdad Pact Republic Indus Treaty 1965 War 1971 War Project - 706 Islamisation Baloch insurgency Kargil War
Liberalization War in North - West Pakistan Geography Features Beaches Deserts Glaciers Islands Lakes Mountains Passes Rivers Valleys Waterfalls Wetlands Areas
Arabian Sea Gwadar Bay Indus Plain Pothohar Plateau Salt Range Sistan Basin Geology Coal fields Gas fields Minerals Oil fields Tectonics Volcanoes Floods
Environment Botanical gardens Ecoregions Environmental issues Forests Protected areas national parks game reserves sanctuaries Wildlife flora fauna Zoos Other
topics Archaeological sites Climate weather records Borders Natural disasters earthquakes floods Subdivisions provinces districts cities World Heritage Sites
Governance State President National Security Council ( C NS ECC AEDB NCA ) Government National government Cabinet Ministries Prime Minister Provincial
governments Governors Chief Ministers Local government Union councils Legislative Parliament ( Majlis -
</item 4>

<item 5>
National Assembly of Pakistan
Cabinet Ministries Prime Minister Provincial governments Governors Chief Ministers Local government Union councils Legislative Parliament ( Majlis - e-Shoora )
Senate ( upper house ) Chairman National Assembly ( lower house ) Speaker Provincial assemblies Jirga ( tribal assembly ) Judicial Supreme Council Supreme Court
Chief Justice Shariat Court High Courts District Courts Politics Elections Foreign relations Feudalism Intelligence community Political parties Martial law Law
Constitution LFO PPC WPB PCO Human rights Forced disappearance LGBT LGBT history Law enforcement Police Criminal Investigation ( CID ) Anti-Narcotics ( ANF )
Capital punishment Terrorism State terrorism Military History Army Air force Navy Marines Coast Guard Paramilitary Nuclear Economy Infrastructure Electricity
Thermal Hydro nuclear solar wind Foreign aid Fuel extraction Housing Planning Commission Post Poverty Tallest buildings Telecommunications Pakistan Remote
Sensing Satellite Transportation bridges Water management Water supply and sanitation Industry Aerospace Agriculture Defence Automobile Fishery Forestry
Husbandry Labour child Media Mining Pharmaceuticals Textiles Silk Tourism Commerce Banking banks Companies Investment board Rupee ( currency ) Securities and
Exchange Commission Stock markets Trading Corporation Policy programmes Corporatisation Directive investment Industrialisation Military economisation
Nationalisation Privatisation Public - private partnering Redundant Islamic economisation Society and culture Society Crime Culture Education institutions
Feudalism Gender discrimination Healthcare hospitals Human rights LGBT Marriage Media Naming List of Pakistanis
</item 5>

<item 6>
Qaumi Taranah
Qaumi Taranah - wikipedia Qaumi Taranah Jump to : navigation , search Qaumi Taranah قومی ترانہ English : National Anthem of Pakistan National Anthem National
anthem of Pakistan Lyrics Hafeez Jullundhri , June 1952 Music Ahmad G. Chagla , 21 August 1949 Adopted 13 August 1954 Relinquished Present Audio sample Qaumi
Taranah ( Instrumental ) file help Ahmad G. Chagla composed the music of the National Anthem of Pakistan in 1949 Ahmed Rushdi recorded the National Anthem of
Pakistan in 1954 The Qaumi Taranah ( Urdu : قومی ترانہ ‬ ‎ , Qaumī Tarānah pronounced ( ˈqɔː. mi ˈt̪ə. rɑː. nɑ ) , lit .
</item 6>

<item 7>
Qaumi Taranah
1954 -- Officially adopted as the national anthem and broadcast for the first time on Radio Pakistan on 13 August 1955 -- Sung by 11 famous Pakistani singers
including Ahmad Rushdi , Shamim Bano , Kokab Jehan , Rasheeda Begum , Najam Ara , Naseema Shaheen , Zwar Hussain , Akhtar Abbas , Ghulam Dastgir , Anwar Zaheer
and Akhtar Wassi 1996 -- Rendered in electric guitar for the first time by Pakistani rock band Junoon in their album Inquilaab 2009 -- Rendered as an acoustic
instrumental for the first time by Pakistani musician Jehangir Aziz Hayat 2011 -- On 14 August , 5,857 people gathered in a stadium in Karachi to sing the Qaumi
Taranah and set a new world record for most people gathered to sing a national anthem simultaneously . 2012 -- On 20 October , 42,813 people gathered in a
stadium in Lahore to sing the Qaumi Taranah and set a new world record for most people gathered to sing a national anthem simultaneously , which was certified
by Guinness World Records .
</item 7>

<item 8>
Qaumi Taranah
The record was subsequently broken on 26 March 2014 in Bangladesh . 2017 -- The Coke Studio released a collaborative rendition of Qaumi Taranah on 4 August by
the featured artistes , to celebrate the 70 years of Pakistan in the tenth season . 2017 -- An Indian A capella band Voxchord sent an independence gift to the
people of Pakistan by singing Pakistan 's national anthem . It was indeed a surprise for the people of Pakistan . The video was shared by ' Voice of Ram ' -- An
Indo - Pak peace initiative page on Facebook . See also ( edit ) Pakistan portal Tarana - e-Pakistan Dil Dil Pakistan Flag of Pakistan Radio Pakistan State
emblem of Pakistan References ( edit ) ^ Jump up to : `` Information of Pakistan '' . Infopak.gov.pk . Archived from the original on 2007 - 10 - 26 . Retrieved
2013 - 01 - 31 . Jump up ^ `` Death Anniversary of Ahmed Rushdi '' . Duniya News . Retrieved 1 September 2016 . Jump up ^ National Anthem.
</item 8>

<item 9>
National Assembly of Pakistan
631 0.47 % 0 9 National Peoples Party 197,829 0.44 % 0 10 Pakistan Muslim League ( Q ) 1,409,905 3.11 % 0 0 11 Awami National Party 453,057 1.00 % 0 0 12 Qaumi
Watan Party ( Sherpao ) 46,574 0.10 % 0 0 13 Pakistan Muslim League ( Z ) 128,510 0.28 % 0 0 14 National Party 61,148 0.13 % 0 0 15 Awami Muslim League Pakistan
93,046 0.20 % 0 0 16 Awami Jamhuri Ittehad Pakistan 71,175 0.16 % 0 0 17 Balochistan National Party 63,979 0.14 % 0 0 18 All Pakistan Muslim League 54,231 0.12
% 0 0 19 Independents 5,880,658 12.96 % 27 8 0 0 8 Total 45,388,
</item 9>

<item 10>
Qaumi Taranah
In 1950 , the impending state visit of the Shah of Iran added urgency to the matter and resulted in the Government of Pakistan asking the NAC to submit an
anthem without further delay . The NAC Chairman , then Federal Minister for Education , Fazlur Rahman , asked several poets and composers to write lyrics but
none of the submitted works were deemed suitable . The NAC also examined several different tunes and eventually selected the one presented by Ahmed G. Chagla
and submitted it for formal approval . On 21 August 1949 , the Government of Pakistan adopted Chagla 's tune for the national anthem . The anthem , without
lyrics , was performed for the first time for a foreign head of state on the state visit of the Shah of Iran to Pakistan in Karachi on 1 March 1950 by a
Pakistan Navy band . It was later played for Prime Minister Liaquat Ali Khan during his official visit to the United States on 3 May 1950 . It was played before
the NAC on 10 August 1950 . Official recognition to the national anthem , however , was not given until August 1954 .
</item 10>

<item 11>
Qaumi Taranah
Retrieved 1 September 2016 . Jump up ^ National Anthem. http://anisshakur.tripod.com/id129.html Jump up ^ Michael Jamieson Bristow , National-Anthems.org . ``
Forty National Anthems '' . Retrieved 2006 - 04 - 12 . ^ Jump up to : Aqeel Abbas Jafari ( 2010 ) . Pakistan Chronicle ( in Urdu ) ( 1st ed . ) . 94 / 1 , 26th
St. , Ph. 6 , D.H.A. , Karachi , Pakistan : Wirsa Publishers . p. 42 . ISBN 9789699454004 . ^ Jump up to : `` National Anthem '' . Ministry of Information and
Broadcasting , Government of Pakistan . Archived from the original on 2007 - 10 - 26 . Retrieved 2007 - 11 - 29 . Jump up ^ Mazhar Iqbal , Mazhar.dk . `` Ahmad
Rushdi '' . http://mazhar.dk/film/singers/ahmadrushdi/ .
</item 11>

<item 12>
Qaumi Taranah
http://mazhar.dk/film/singers/ahmadrushdi/ . Retrieved 2006 - 04 - 12 . Jump up ^ Mazhar Iqbal , Mazhar.dk . `` National Anthem of Pakistan '' . Retrieved 2006
- 04 - 12 . Jump up ^ Information Ministry , Government of Pakistan . `` Basic Facts '' . Retrieved 2006 - 04 - 12 . Jump up ^ ( 1 ) , National Anthem of
Pakistan Jump up ^ ( 2 ) , The National Anthem of Pakistan Jump up ^ ( 3 ) , Switch to Urdu from English as official language a hurdle for Pakistan Jump up ^ (
4 ) , History can not be falsely written and manufactured Jump up ^ ( 5 ) , Pakistan Basic Facts Jump up ^ Pasha , Muhammad A. English Composition ( Part II ) .
Lahore : Command Publications . Jump up ^ `` Pakistan creates new anthem record '' . The Express Tribune . 2011 - 08 - 12 . Retrieved 2012 - 01 - 01 . Jump up ^
`` Pakistan reclaims anthem singing record '' .
</item 12>

<item 13>
Qaumi Taranah
Jump up ^ `` Pakistan reclaims anthem singing record '' . The News . Retrieved 2013 - 01 - 31 . Jump up ^ `` Pakistan Record Broken '' . Guinness World Records
. Retrieved 2014 - 03 - 26 . Jump up ^ Rafay Mahmood ( 4 July 2017 ) . `` Exclusive : Coke Studio 10 's line - up will leave you starstruck '' . The Express
Tribune . Retrieved 4 July 2017 . Jump up ^ Coke Studio ( 4 August 2017 ) . `` The National Anthem of Pakistan '' . Retrieved 4 August 2017 -- via YouTube .
Jump up ^ `` Indian group sings a stirring version of Pakistan 's national anthem as Independence Day gift . Watch video '' . http://www.hindustantimes.com/.
2017 - 08 - 13 . Retrieved 2017 - 08 - 15 . External link in work = ( help ) Jump up ^ `` Mash - up combines Pakistan and India 's anthems to make a viral hit
'' . BBC News .
</item 13>

<item 14>
Qaumi Taranah
Official recognition to the national anthem , however , was not given until August 1954 . The NAC distributed records of the composed tune amongst prominent
poets , who responded by writing and submitting several hundred songs for evaluation by the NAC . Eventually , the lyrics written by Hafeez Jullundhri were
approved and the new national anthem was broadcast publicly for the first time on Radio Pakistan on 13 August 1954 , sung by Hafeez Jullundhri himself .
Official approval was announced by the Ministry of Information and Broadcasting on 16 August 1954 . The composer , Ahmed G. Chagla , died in 1953 , before the
new national anthem was officially adopted . In 1955 , there was a performance of the national anthem involving 11 major singers of Pakistan , including Ahmad
Rushdi , Kaukab Jahan , Rasheeda Begum , Najam Ara , Naseema Shaheen , Zawar Hussain , Akhtar Abbas , Ghulam Dastagir , Anwar Zaheer and Akhtar Wasi Ali .
</item 14>

<item 15>
Qaumi Taranah
Music ( edit ) The Qaumi Taranah is a melodious and harmonious rendering of a three - stanza composition with a tune based on eastern music but arranged in such
a manner that it can be easily played by foreign bands . The music , composed by the Pakistani musician and composer , Ahmad G. Chagla in 1949 , reflects his
background in both eastern and western music . Twenty - one musical instruments and thirty - eight different tones are used to play the Qaumi Taranah , the
duration of which is 80 seconds . Lyrics ( edit ) The Urdu lyrics , written by the Pakistani Urdu - language poet , Hafeez Jullundhri in 1952 , have commonality
with Persian , making them understandable in both languages . No verse in the three stanza lyrics is repeated . The anthem has heavy Persian poetic vocabulary
and only uses one exclusively Urdu word ' kā ' . Urdu lyrics كشورِ حسين شاد باد ‬ پاک سرزمین شاد باد ‬ ارضِ پاکستان !
</item 15>

<item 16>
Qaumi Taranah
Contents ( hide ) 1 History 2 Music 3 Lyrics 4 Milestones 5 See also 6 References 7 External links History ( edit ) In early 1948 , A.R. Ghani , a Muslim from
Transvaal , South Africa , offered two prizes of five thousand rupees each for the poet and composer of a new national anthem for the newly independent state of
Pakistan . The prizes were announced through a government press advertisement published in June 1948 . In December 1948 , the Government of Pakistan established
the National Anthem Committee ( NAC ) with the task of coming up with the composition and lyrics for the official national anthem of Pakistan . The NAC was
initially chaired by the Information Secretary , Sheikh Muhammad Ikram , and its members included several politicians , poets and musicians , including Abdur
Rab Nishtar , Ahmad G. Chagla and Hafeez Jullundhri . The NAC encountered early difficulties in finding suitable music and lyrics . When President Sukarno of
Indonesia became the first foreign head of state to visit Pakistan on 30 January 1950 , there was no Pakistani national anthem to be played .
</item 16>

<item 17>
Qaumi Taranah
World United Arab Republic ( 1960 -- 81 ) Kingdom of Iraq ( 1932 -- 58 ) Iraqi Republic ( 1981 -- 2003 ) Afghanistan ( 1943 - 73 ) ( 1978 -- 92 ) Kuwait ( 1951
-- 78 ) Palestine ( de facto until 1996 ) Italics indicates partially - recognized states . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Qaumi_Taranah&oldid=818770978 '' Categories : Asian anthems National anthems National symbols of Pakistan Pakistani
music Pakistan national anthems Hidden categories : CS1 Urdu - language sources ( ur ) CS1 errors : external links Articles with hAudio microformats Articles
containing Urdu - language text All articles with unsourced statements Articles with unsourced statements from August 2017 Articles with unsourced statements
from September 2013 Talk Contents About Wikipedia Azərbaycanca বাংলা Беларуская Български Čeština Deutsch ދިވެހިބަސް
</item 17>

<item 18>
Qaumi Taranah
Archived from the original on 2007 - 10 - 26 . Retrieved 2007 - 12 - 09 . National Anthem of Pakistan Pakistan National Songs National symbols of Pakistan Main
symbols Qaumi Taranah ( national anthem ) State emblem of Pakistan Flag of Pakistan Iman , Ittihad , Nazm ( motto ) Lahore Resolution ( national document ) Urdu
( national language ) People Muhammad Ali Jinnah ( Father of the Nation ) Muhammad Iqbal ( National poet ) Fatima Jinnah ( Mother of the Nation ) Other symbols
Cedrus deodara ( national tree ) Chukar partridge ( national bird ) Jasminum officinale ( national flower ) Markhor ( national animal ) Structures Bab -
e-Khyber ( monument ) Faisal Mosque Mazar - e-Quaid ( mausoleum ) Minar - e-Pakistan ( monument ) Pakistan Monument ( monument ) Quaid - e-Azam Residency
National anthems of Asia National Abkhazia Afghanistan Armenia Artsakh ( Nagorno - Karabakh ) Azerbaijan Bahrain Bangladesh Bhutan Brunei Cambodia China Cyprus
East Timor Egypt Georgia India Indonesia Iran Iraq Israel Japan Jordan Kazakhstan North Korea South Korea
</item 18>

<item 19>
Qaumi Taranah
rɑː. nɑ ) , lit . `` National Anthem '' ) , also known as Pāk Sarzamīn ( Urdu : پاک سرزمین ‬ ‎ , pronounced ( ˈpɑːk ˈsər. zə. miːn ) , lit . `` The Sacred Land
'' ) , is the national anthem of Pakistan . Its music was composed by Ahmad G. Chagla in 1949 , preceding the lyrics , which were written by Hafeez Jullundhri
in 1952 . It was officially adopted as Pakistan 's national anthem in August 1954 and was recorded in the same year by eleven major singers of Pakistan
including Ahmad Rushdi , Kaukab Jahan , Rasheeda Begum , Najam Ara , Naseema Shaheen , Zawar Hussain , Akhtar Abbas , Ghulam Dastagir , Anwar Zaheer and Akhtar
Wasi Ali .
</item 19>

<item 20>
Qaumi Taranah
BBC News . 2017 - 08 - 14 . Retrieved 2017 - 08 - 15 . Jump up ^ `` Indian A capella group sings Pakistan 's national anthem on 71st Independence Day '' .
Firstpost. 2017 - 08 - 14 . Retrieved 2017 - 08 - 15 . Jump up ^ Staff , Images ( 2017 - 08 - 12 ) . `` Indians sing the Pakistani national anthem as a gift for
our Independence Day '' . Images . Retrieved 2017 - 08 - 15 . External links ( edit ) This article contains Urdu text . Without proper rendering support , you
may see unjoined letters running left to right or other symbols instead of Urdu script . Wikimedia Commons has media related to : Qaumi Taranah ( category ) Pak
Sar Zameen Shad Bad Lyrics Pakistan : Qaumī Tarānah -- Audio of the national anthem of Pakistan , with information and lyrics Ministry of Information and
Broadcasting , Government of Pakistan . `` National Anthem '' . Archived from the original on 2007 - 10 - 26 .
</item 20>
=== END ITEM id=80d7de63cd86954d ===
