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

=== ITEM id=80f5307130aecb1c ===
Gold sentences and facts:
Sentence 0: Gunnar Eric Nelson (born September 20, 1967) is an American musician, singer, and songwriter and international multi-platinum recording artist.
  Fact 0.0: Gunnar Eric Nelson was born on September 20, 1967.
  Fact 0.1: Gunnar Eric Nelson is an American musician.
  Fact 0.2: Gunnar Eric Nelson is an American singer.
  Fact 0.3: Gunnar Eric Nelson is an American songwriter.
  Fact 0.4: Gunnar Eric Nelson is an international multi-platinum recording artist.
Sentence 1: Florence Leontine Mary Welch (born 28 August 1986) is an English musician, singer and songwriter, best known as the vocalist of indie rock band Florence and the Machine.
  Fact 1.0: Florence Leontine Mary Welch was born on 28 August 1986.
  Fact 1.1: Florence Leontine Mary Welch is an English musician.
  Fact 1.2: Florence Leontine Mary Welch is an English singer.
  Fact 1.3: Florence Leontine Mary Welch is an English songwriter.
  Fact 1.4: Florence Leontine Mary Welch is best known as the vocalist of the indie rock band Florence and the Machine.

Retrieved items:
<item 1>
Gunnar Nelson (musician)
Gunnar Eric Nelson (born September 20, 1967) is an American musician, singer, and songwriter and international multi-platinum recording artist.
</item 1>

<item 2>
Raindancer
Raindancer was an electroacoustic rock band formed in Newport, Wales in the early 1990s.

 The band featured Grant Nicholas and Jon Lee, who later became founding members of Feeder.
</item 2>

<item 3>
Graham Norton
Graham William Walker (born 4 April 1963), better known as Graham Norton, is an Irish television and radio presenter, DJ, comedian, actor, and writer.

 He is a five-time BAFTA TV Award winner for his comedy chat show "The Graham Norton Show".

 Previously shown on BBC Two, it took the prestigious Friday night slot on BBC One from "The Jonathan Ross Show" in 2010.
</item 3>

<item 4>
Lungs (album)
Lungs is the debut studio album by English indie rock band Florence and the Machine, released on 3 July 2009 on Island Records.

 Frontwoman Florence Welch experimented with and honed the album's sound with bandmate Isabella Summers, while also collaborating with five record producers
including James Ford, Paul Epworth, Steve Mackey.

 The music on "Lungs" established Florence and the Machine as an internationally successful rock act, and also featured the group's successful mix of string
arrangements centered around Welch's vocal prowess.
</item 4>

<item 5>
Florence Welch
Florence Leontine Mary Welch (born 28 August 1986) is an English musician, singer and songwriter, best known as the vocalist of indie rock band Florence and the
Machine.
</item 5>

<item 6>
Nelson (band)
Nelson is an American rock band founded by singer/songwriters Matthew and Gunnar Nelson (twin sons of Ricky Nelson and Kristin Nelson).

 The band achieved success during the early 1990s with their double platinum debut album "After the Rain", which featured the number-one hit "(Can't Live
Without Your) Love and Affection".
</item 6>

<item 7>
Sweet Nothing
"Sweet Nothing" is a song by Scottish recording artist and record producer Calvin Harris from his third studio album, "18 Months" (2012).

 It features vocals from Florence and the Machine singer Florence Welch.

 Harris previously worked with the band in a remix of their single, "Spectrum" (2012).

 While recording "18 Months", Harris expressed interest in working with Welch.

 He mentioned that it was not easy and he had to chase her, due to schedule conflicts.

 Welch accepted his invitation and the two recorded "Sweet Nothing".

 The track premiered on "The Chris Moyles Show" on BBC Radio 1 on 28 August 2012 and was later released as the fifth single from the album on 12 October 2012.
</item 7>

<item 8>
Ceremonials Tour
The Ceremonials Tour was the second concert tour by English indie rock band Florence and the Machine.

 The tour included performances at Music festivals because it is lead singer Florence Welch's favourite way to perform live.

 Welch had originally planned to spend over one year touring for "Ceremonials" (their previous tour lasted almost three and a half years) before announcing that
the December 2012 dates would be the final performances of the tour.

 On 25 February 2013 it was announced that Florence and the Machine would be playing at the Coke Live Music Festival in Poland on 10 August 2013, and on 26
March 2013 it was announced that the band would be playing at Chime for Change's "The Sound of Change Live" concert at London's Twickenham Stadium alongside
Beyoncé, Ellie Goulding and Haim, amongst others.
</item 8>

<item 9>
Florence and the Machine
Florence and the Machine (stylised as Florence + the Machine) are an English indie rock band that formed in London in 2007, consisting of lead singer Florence
Welch, keyboardist Isabella Summers, and a collaboration of other artists.

 The band's music received praise across the media, especially from the BBC, which played a large part in their rise to prominence by promoting Florence and the
Machine as part of "BBC Introducing".

 At the 2009 Brit Awards they received the Brit Awards "Critics' Choice" award.

 The band's music is renowned for its dramatic and eccentric production and also Welch's powerful vocal performances.
</item 9>

<item 10>
Lover to Lover
"Lover to Lover" is a song by English indie rock band Florence and the Machine.

 The song was released on 30 November 2012, as a digital download on iTunes as the fifth and final single from their second studio album "Ceremonials" (2011).

 The song was written by Florence Welch and Francis "Eg" White and produced by Paul Epworth.

 The Ceremonials Tour version of "Lover to Lover" is an edited version of the original with further production by Chris Hayden.

 The song became the band's first single to miss the top 200 in the UK Singles Chart.
</item 10>

<item 11>
Gaahl
Kristian Eivind Espedal (born 7 August 1975), better known by his stage name Gaahl, is a Norwegian vocalist and artist.

 He is best known as the former frontman of Norwegian black metal band Gorgoroth.

 He is also the founder and frontman of Trelldom and Gaahlskagg.

 Since leaving Gorgoroth he has been involved with God Seed, Wardruna, and Gaahls Wyrd.

 He was the focus of the documentary "True Norwegian Black Metal" and also appeared in the film "Flukt".
</item 11>

<item 12>
Florence Welch (born 1986) leads English indie-rock band Florence + the Machine, formed in 2007 and acclaimed for dramatic production and powerful vocals. Their
debut, *Lungs* (2009), established international success; *Ceremonials* (2011) produced singles including “Shake It Out,” “What the Water Gave Me,” “Spectrum,”
“Never Let Me Go,” “No Light, No Light,” and “Lover to Lover.” Welch
</item 12>

<item 13>
Never Let Me Go (Florence and the Machine song)
"Never Let Me Go" is a song by English indie rock band Florence and the Machine from their second studio album, "Ceremonials" (2011).

 The song was written by Florence Welch and Paul Epworth while production was handled by Epworth.

 Island Records released the song as the third single from the album on 30 March 2012.

 The band first premiered the song during one of their concerts before the release of the album on 15 October 2011.

 A Clams Casino remix of the song was placed on the 12" white vinyl single which was available for pre-order on 22 March 2012.
</item 13>

<item 14>
Spectrum (Say My Name)
"Spectrum" is a song by English indie rock band Florence and the Machine from their second studio album "Ceremonials" (2011).

 It was written by lead singer Florence Welch and Paul Epworth with production being handled by Epworth.

 The band premiered the song during a concert at Brooklyn's Creators Project on 15 October 2011, prior to the release of the album.

 The album version of "Spectrum" is a downtempo orchestral pop, R&B, krautrock and disco song.

 The accompanying music video for the song premiered on 30 May 2012.

 It was directed by David LaChapelle and John Byrne.
</item 14>

<item 15>
Warrel Dane
Warrel Dane (born March 7, 1969) is the lead singer of the American power metal band Sanctuary.

 He is also known as the former lead singer of currently inactive progressive metal band Nevermore.

 He is a natural baritone, though he was known for his high-pitched vocals with Serpent's Knight and on the first two Sanctuary albums.

 Later in his career, Dane became more notable for his distinctively deep, dramatic voice.
</item 15>

<item 16>
Rachel Willis-Sørensen
Rachel Willis-Sørensen (born 1984) is an American operatic soprano.

 She was a winner of the Metropolitan Opera National Council Auditions in 2010.

 In 2014, she won first prize, the Birgit Nilsson Prize, and the Zarzuela Prize of the Operalia competition.

 Other awards include first place in the 2009 Eleanor McCollum Competition for Young Singers in Houston and the 2010 Sara Tucker Grant from the Richard Tucker
Music Foundation.
</item 16>

<item 17>
No Light, No Light
No Light, No Light is a song by English indie rock band Florence and the Machine from their second studio album, "Ceremonials" (2011).

 The song was written by band members Florence Welch and Isabella Summers while the production was handled by Paul Epworth.

 Island Records released the song as the second single from the album on 16 January 2012.

 The song was the first one written for the album in the band's tour bus in Amsterdam.

 Lyrically, in the song, Welch is expressing frustration about the state of her fragile relationship and she further tries to keep it together.

 "No Light, No Light" received positive reviews by music critics who generally praised Welch's vocals and the drum-led instrumentation.

 It was also placed on several critics' year-end lists of best singles.

 The song peaked at number fifty on the UK Singles Chart, the Irish Singles Chart and number thirty nine on the US "Billboard" Alternative Songs chart.
</item 17>

<item 18>
Terri Nunn
Terri Kathleen Nunn (born June 26, 1961), is an American singer and actress.

 She is best known as the lead vocalist of the new wave/synthpop band Berlin.
</item 18>

<item 19>
What the Water Gave Me (song)
"What the Water Gave Me" is a song by English indie rock band Florence and the Machine from their second studio album "Ceremonials" (2011).

 The song was written by lead singer Florence Welch and Francis "Eg" White, and produced by Paul Epworth.

 It was released on 23 August 2011 as the first promotional single from "Ceremonials".

 After the band performed the song in Berkeley, California on 12 June 2011, the studio version premiered on Florence and the Machine's official website.

 Welch decided to name the song "What the Water Gave Me" after seeing a Frida Kahlo painting of the same name.

 During an interview, she confirmed that the song was inspired by English writer Virginia Woolf.
</item 19>

<item 20>
Grant Nicholas
Grantley Jonathan "Grant" Nicholas (born 12 November 1967) is a Welsh musician, best known as the lead singer and lead guitarist of the rock band Feeder.
</item 20>
=== END ITEM id=80f5307130aecb1c ===

=== ITEM id=7ff97e33c2fcae84 ===
Gold sentences and facts:
Sentence 0: The first mention of the expression `` Apostles ' Creed '' occurs in a letter of AD 390 from a synod in Milan and may have been associated with the belief , widely accepted in the 4th century , that , under the inspiration of the Holy Spirit , each of the Twelve Apostles contributed an article of a creed .
  Fact 0.0: The first mention of the expression Apostles' Creed occurs in a letter of AD 390.
  Fact 0.1: The letter was from a synod in Milan.
  Fact 0.2: The expression Apostles' Creed may have been associated with a belief.
  Fact 0.3: The belief was widely accepted in the 4th century.
  Fact 0.4: The belief was that, under the inspiration of the Holy Spirit, each of the Twelve Apostles contributed an article of a creed.
Sentence 1: The title Symbolum Apostolicum ( Symbol or Creed of the Apostles ) appears for the first time in a letter , probably written by Ambrose , from a Council in Milan to Pope Siricius in about AD 390 `` Let them give credit to the Creed of the Apostles , which the Roman Church has always kept and preserved undefiled '' . But what existed at that time was not what is now known as the Apostles ' Creed but a shorter statement of belief that , for instance , did not include the phrase `` maker of heaven and earth '' , a phrase that may have been inserted only in the 7th century .
  Fact 1.0: The title Symbolum Apostolicum (Symbol or Creed of the Apostles) appears for the first time in a letter.
  Fact 1.1: The letter was probably written by Ambrose.
  Fact 1.2: The letter was from a Council in Milan to Pope Siricius.
  Fact 1.3: The letter dates to about AD 390.
  Fact 1.4: The letter says: Let them give credit to the Creed of the Apostles, which the Roman Church has always kept and preserved undefiled.
  Fact 1.5: What existed at that time was not what is now known as the Apostles' Creed.
  Fact 1.6: What existed at that time was a shorter statement of belief.
  Fact 1.7: That shorter statement did not include the phrase maker of heaven and earth, for instance.
  Fact 1.8: The phrase maker of heaven and earth may have been inserted only in the 7th century.

Retrieved items:
<item 1>
Apostles' Creed
Anglican communion ( edit ) The Apostles ' Creed is used in the non-Eucharistic services of Matins and Evening Prayer ( Evensong ) . It is invoked after the
recitation or singing of the Canticles , and it is the only part of the services in which the congregation traditionally turns to face the altar , if they are
seated transversely in the quire . Episcopal Church ( United States ) ( edit ) The Episcopal Church uses the Apostles ' Creed as a Baptismal Covenant for those
who are to receive the Rite of Baptism . Regardless of age , candidates are to be sponsored by parents and / or godparents . Youths able to understand the
significance of the Rite may go through the ritual speaking for themselves . Younger children and infants rely on their sponsors to act upon their behalf . 1 .
The celebrant calls for the candidates for Baptism to be presented . 2 . The catechumen or sponsors state their request for Baptism . 3a .
</item 1>

<item 2>
Apostles' Creed
See also ( edit ) Christianity portal Nicene Creed Chalcedonian Creed Lutheran Book of Worship Virgin birth of Jesus Passion of Jesus One , Holy , Catholic ,
and Apostolic Church Notes ( edit ) Jump up ^ Not in the sense that the word `` symbol '' has in modern English , but in the original meaning of the word ,
derived from `` Latin symbolum , sign , token , from Greek σύμβολον , token for identification ( by comparing with its counterpart ) , from συμβάλλειν , to
throw together , compare '' . Jump up ^ In a suggested revision of 1923 , this line has `` of the Holy Ghost '' . The Scottish Book of Common Prayer ( 1637 )
has `` which was conceived of the holy Ghost '' . This goes back to the 1559 Book of Common Prayer , which has `` whiche was conceived of the holy Ghost '' .
Jump up ^ This ecumenical version of the English Language Liturgical Consultation ( ELLC ) and its predecessor .
</item 2>

<item 3>
Apostles' Creed
1 Evangelical Lutheran Worship 5.4. 2 Lutheran Service Book 5.4. 3 Church of Denmark 5.5 United Methodist Church 6 Liturgical use in Western Christianity 6.1
Catholic Church 6.1. 1 Rite of Baptism 6.1. 2 Profession of faith at Mass 6.1. 3 Use in the Divine Office 6.2 Anglican Communion 6.2. 1 Episcopal Church (
United States ) 6.3 Lutheran Church 6.4 Methodism 7 See also 8 Notes 9 References 10 Further reading 11 External links 11.1 English translations Origin ( edit )
The title Symbolum Apostolicum ( Symbol or Creed of the Apostles ) appears for the first time in a letter , probably written by Ambrose , from a Council in
Milan to Pope Siricius in about AD 390 `` Let them give credit to the Creed of the Apostles , which the Roman Church has always kept and preserved undefiled ''
.
</item 3>

<item 4>
Apostles' Creed
Apostles ' Creed - wikipedia Apostles ' Creed Jump to : navigation , search The rubric above this 13th - century illuminated manuscript translates `` twelve
articles of faith set out by twelve apostles '' . The Apostles ' Creed ( Latin : Symbolum Apostolorum or Symbolum Apostolicum ) , sometimes entitled Symbol of
the Apostles , is an early statement of Christian belief -- a creed or `` symbol '' . It is widely used by a number of Christian denominations for both
liturgical and catechetical purposes , most visibly by liturgical Churches of Western tradition , including the Catholic Church , Lutheranism and Anglicanism .
It is also used by Presbyterians , Methodists and Congregationalists . The Apostles ' Creed is Trinitarian in structure with sections affirming belief in God
the Father , Jesus Christ His Son and the Holy Spirit . The Apostles ' Creed was based on Christian theological understanding of the Canonical gospels , the
letters of the New Testament and to a lesser extent the Old Testament . Its basis appears to be the old Roman Creed known also as the Old Roman Symbol .
</item 4>

<item 5>
Apostles' Creed
Its basis appears to be the old Roman Creed known also as the Old Roman Symbol . Because of the early origin of its original form , it does not address some
Christological issues defined in the Nicene and other Christian Creeds . It thus says nothing explicitly about the divinity of either Jesus or the Holy Spirit .
This makes it acceptable to many Arians and Unitarians . Nor does it address many other theological questions which became objects of dispute centuries later .
The first mention of the expression `` Apostles ' Creed '' occurs in a letter of AD 390 from a synod in Milan and may have been associated with the belief ,
widely accepted in the 4th century , that , under the inspiration of the Holy Spirit , each of the Twelve Apostles contributed an article of a creed . Contents
( hide ) 1 Origin 2 Musical settings 3 Text in Latin 4 Text in Greek 5 English translations 5.1 Ecumenical version 5.2 Roman Catholic Church 5.2. 1 Articles 1
-- 12 5.2. 2 Articles 9 -- 10 5.3 Church of England 5.4 Lutheran Church 5.4.
</item 5>

<item 6>
Apostles' Creed
180 ) . While the individual statements of belief that are included in the Apostles ' Creed -- even those not found in the Old Roman Symbol -- are found in
various writings by Irenaeus , Tertullian , Novatian , Marcellus , Rufinus , Ambrose , Augustine , Nicetas , and Eusebius Gallus , the earliest appearance of
what we know as the Apostles ' Creed was in the De singulis libris canonicis scarapsus ( `` Excerpt from Individual Canonical Books '' ) of St. Pirminius (
Migne , Patrologia Latina 89 , 1029 ff . ) , written between 710 and 714 . Bettenson and Maunder state that it is first from Dicta Abbatis Pirminii de singulis
libris canonicis scarapsus ( idem quod excarpsus , excerpt ) , c. 750 . This longer Creed seems to have arisen in what is now France and Spain . Charlemagne
imposed it throughout his dominions , and it was finally accepted in Rome , where the Old Roman Symbol or similar formulas had survived for centuries .
</item 6>

<item 7>
Apostles' Creed
Ἀμήν . English translations ( edit ) Ecumenical version ( edit ) 15th - century Flemish tapestry illustrating the first four articles of the Creed The English
Language Liturgical Consultation ( ELLC ) is an international ecumenical group whose primary purpose is to provide ecumenically accepted texts for those who use
English in their liturgy . In 1988 it produced a translation of the Apostles ' Creed , distinguished among other things by its avoidance of the word `` his ''
in relation to God . The text is as follows : I believe in God , the Father almighty , creator of heaven and earth . I believe in Jesus Christ , God 's only Son
, our Lord , who was conceived by the Holy Spirit , born of the Virgin Mary , suffered under Pontius Pilate , was crucified , died , and was buried ; he
descended to the dead . On the third day he rose again ; he ascended into heaven , he is seated at the right hand of the Father , and he will come to judge the
living and the dead .
</item 7>

<item 8>
Apostles' Creed
But what existed at that time was not what is now known as the Apostles ' Creed but a shorter statement of belief that , for instance , did not include the
phrase `` maker of heaven and earth '' , a phrase that may have been inserted only in the 7th century . This illumination from a 13th - century manuscript shows
the apostles writing the Creed , receiving inspiration from the Holy Spirit . The account of the origin of this creed , the forerunner and principal source of
the Apostles ' Creed , as having been jointly created by the Apostles under the inspiration of the Holy Spirit , with each of the twelve contributing one of the
articles , was already current at that time . The earlier text evolved from simpler texts based on Matthew 28 : 19 , part of the Great Commission , and it has
been argued that it was already in written form by the late 2nd century ( c. 180 ) .
</item 8>

<item 9>
Apostles' Creed
It has been argued nonetheless that it dates from the second half of the 5th century , though no earlier . Some have suggested that the Apostles ' Creed was
spliced together with phrases from the New Testament . For instance , the phrase `` descendit ad inferos '' ( `` he descended into hell '' ) echoes Ephesians 4
: 9 , `` κατέβη εἰς τὰ κατώτερα μέρη τῆς γῆς '' ( `` he descended into the lower , earthly regions '' ) . It is of interest that this phrase first appeared in
one of the two versions of Rufinus in AD 390 and then did not appear again in any version of the creed until AD 650 . This phrase and that on the communion of
saints are articles found in the Apostles ' Creed , but not in the Old Roman Symbol nor in the Nicene Creed . Musical settings ( edit ) Musical settings of the
Symbolum Apostolorum as a motet are rare .
</item 9>

<item 10>
Apostles' Creed
Archived from the original on June 5 , 2011 . Retrieved May 19 , 2011 . ^ Jump up to : `` Apostles ' Creed '' , Dictionary of the Christian Church , Oxford
University Press , 2005 , p. 90 , ISBN 978 - 0 - 19 - 280290 - 3 . Jump up ^ Day , Gardiner Mumford ( 1963 ) , The Apostles ' Creed : an interpretation for
today , Scribner , p. 33 . Jump up ^ McGiffert , Arthur Cushman ( 2008 ) , The Apostles ' Creed : Its Origin , Its Purpose , and Its Historical Interpretation ,
p. 42 , ISBN 0 - 559 - 85199 - 5 . Jump up ^ Bettenson , Henry , ed. ( 1963 ) , Documents of the Christian Church ( 2nd ed . ) , London , p. 23 . Jump up ^
Lynch , Joseph ( 1992 ) , The Medieval Church , London and NY : Longman , p. 7 .
</item 10>
=== END ITEM id=7ff97e33c2fcae84 ===

=== ITEM id=1bfc13491a0f066d ===
Gold sentences and facts:
Sentence 0:  His siblings were Abby, Nelson, Laurance, Winthrop, and David.
  Fact 0.0: Abby was his sibling.
  Fact 0.1: Nelson was his sibling.
  Fact 0.2: Laurance was his sibling.
  Fact 0.3: Winthrop was his sibling.
  Fact 0.4: David was his sibling.
Sentence 1: David Rockefeller (June 12, 1915 – March 20, 2017) was an American banker who was chairman and chief executive of Chase Manhattan Corporation.
  Fact 1.0: David Rockefeller lived from June 12, 1915 to March 20, 2017.
  Fact 1.1: David Rockefeller was an American banker.
  Fact 1.2: David Rockefeller was chairman of Chase Manhattan Corporation.
  Fact 1.3: David Rockefeller was chief executive of Chase Manhattan Corporation.

Retrieved items:
<item 1>
William B. Harrison Jr.
William B. Harrison Jr., born August 12, 1943, in Rocky Mount, North Carolina, is the former CEO and chairman of JPMorgan Chase.

 He attended high school at Virginia Episcopal School, where he was a basketball star.

 He attended the University of North Carolina at Chapel Hill, where he was admitted to the Zeta Psi fraternity.

 Having risen through the ranks of Chemical Bank before succeeding Walter V. Shipley during the Chemical Bank takeover of the Chase Manhattan Corporation, he
and Douglas A. Warner III, then CEO of J.P. Morgan & Co., were the principal architects of the US$30.9 billion Chase and J.P. Morgan & Co. merger of 2000.

 Harrison has been a director of the Firm or a predecessor institution since 1991.

 Harrison is also a director of Merck & Co., Inc.
</item 1>

<item 2>
383 Madison Avenue
383 Madison Avenue is an office building owned and occupied by JP Morgan Chase in New York City on a full block bound by Madison Avenue and Vanderbilt Avenue
between East 46th and 47th Streets.

 Formerly known as the Bear Stearns Building, it housed the world headquarters of the now-defunct Bear Stearns from the building's completion until Bear's
collapse and sale to JPMorgan Chase in 2008.

 The building now houses the New York offices for J.P. Morgan's investment banking division, which formerly occupied 277 Park Avenue.

 Both 383 Madison and 277 Park are adjacent to JPMorgan Chase's world headquarters at 270 Park Avenue.
</item 2>

<item 3>
John D. Rockefeller III
John Davison Rockefeller III (March 21, 1906 – July 10, 1978) was a philanthropist and third-generation member of the prominent Rockefeller family.

 He was the eldest son of philanthropists John D. Rockefeller Jr. and Abby Aldrich Rockefeller.

 His siblings were Abby, Nelson, Laurance, Winthrop, and David.
</item 3>

<item 4>
Robin Chase
Robin Chase is a transportation entrepreneur.

 She is co-founder and former CEO of Zipcar.

 She is also the founder and former CEO of Buzzcar, a peer-to-peer car sharing service, acquired by Drivy.

 She also started the defunct GoLoco.org, a ride-sharing company.

 She is co-founder and Executive Chairman of Veniam, a vehicle network communications company.

 She authored the book, Peers Inc: How People and Platforms are Inventing the Collaborative Economy and Reinventing Capitalism.
</item 4>

<item 5>
Chase Bank
JPMorgan Chase Bank, N.A., doing business as Chase Bank, is a national bank that constitutes the consumer and commercial banking subsidiary of the U.S.
multinational banking and financial services holding company, JPMorgan Chase.

 The bank was known as Chase Manhattan Bank until it merged with J.P. Morgan & Co. in 2000.

 Chase Manhattan Bank was formed by the merger of the Chase National Bank and The Manhattan Company in 1955.

 The bank has been headquartered in Columbus, Ohio since its merger with Bank One Corporation in 2004.

 The bank acquired the deposits and most assets of Washington Mutual.
</item 5>

<item 6>
270 Park Avenue
270 Park Avenue (also known as the JPMorgan Chase Tower and formerly the Union Carbide Building) is a high-rise office building located in Midtown Manhattan,
New York City.

 It was designed by Natalie de Blois for Skidmore, Owings & Merrill.
</item 6>

<item 7>
Wheelock Whitney
Wheelock Whitney may refer to one of three members of the Whitney family:
</item 7>

<item 8>
David Rockefeller
David Rockefeller (June 12, 1915 – March 20, 2017) was an American banker who was chairman and chief executive of Chase Manhattan Corporation.

 He was the oldest living member of the Rockefeller family and family patriarch from August 2004 until his death in March 2017.

 Rockefeller was a son of John D. Rockefeller Jr. and Abby Aldrich Rockefeller, and a grandson of John D. Rockefeller and Laura Spelman Rockefeller.
</item 8>

<item 9>
John Hay Whitney
John Hay Whitney (August 17, 1904 – February 8, 1982), colloquially known as Jock Whitney, was U.S. Ambassador to the United Kingdom, publisher of the "New York
Herald Tribune", and president of the Museum of Modern Art.

 He was a member of the Whitney family.
</item 9>

<item 10>
Walter V. Shipley
Walter V. Shipley (born November 2, 1935) was the former Chairman and Chief Executive Officer of Chase Manhattan Bank and, before that, the company with which
it merged Chemical Bank.

 Shipley was named chief executive of Chemical in 1981 and held the position through 1999 and remained at the bank as chairman through January 2000, just prior
to the bank's merger with J.P. Morgan & Co..

 During his 18-year tenure, Shipley oversaw Chemical's mergers with Texas Commerce Bank in 1987, Manufacturers Hanover in 1991 and Chase Manhattan Bank in 1996.
</item 10>

<item 11>
James Scollay Whitney
James Scollay Whitney (May 19, 1811 – October 24, 1878) was an American business executive and politician.

 He was the father of Henry Melville Whitney and William Collins Whitney, founders of the Whitney family business interests.
</item 11>

<item 12>
Roscoe Channing
Roscoe H. Channing, Jr. (January 7, 1868 – April 1, 1961) was an All-American football player, member of the Rough Riders and mining executive.

 Channing was an All-American halfback for Princeton University.

 He was one of eleven players selected by Caspar Whitney for the first ever College Football All-America Team in 1889.

 When the Spanish–American War commenced in 1898, Channing enlisted in Theodore Roosevelt's Rough Riders.

 Roosevelt took pride in how many Ivy League football players enlisted in the Rough Riders.

 Channing later went into the mining business and managed the mining operations of the Whitney family.

 In the 1920s, he formed a partnership with his friend Cornelius Vanderbilt Whitney.

 The two formed the Hudson Bay Mining and Smelting Company in Flin Flon, Saskatchewan, Canada, and Channing served as the company's President.

 Channing died in 1961.
</item 12>

<item 13>
Rockefeller family
The Rockefeller family ( ) is an American industrial, political, and banking family that made one of the world's largest fortunes in the oil business during the
late 19th and early 20th centuries, with John D. Rockefeller and his brother William Rockefeller primarily through Standard Oil.

 The family is also known for its long association with and control of Chase Manhattan Bank.

 They are considered to be one of the most powerful families, if not the most powerful family, in the history of the United States.
</item 13>

<item 14>
Hope Aldrich Rockefeller
Hope Aldrich Rockefeller (born May 17, 1938) is an American newspaper publisher.

 She is the eldest daughter of philanthropist John Davison Rockefeller III (1906–1978) and Blanchette Ferry Hooker (1909–1992).

 Her elder brother is former Senator John Davison "Jay" Rockefeller IV (born 1937).
</item 14>

<item 15>
Charles A. Agemian
Charles A. Agemian (July 22, 1909 – March 30, 1996) was an American banker who took early retirement from Chase Manhattan Bank, where he was executive vice
president of operations, to become chairman and chief executive officer of the Hackensack Trust Co., which later was renamed Garden State National Bank.
</item 15>

<item 16>
Charles Andrew Whitney
Charles Andrew Whitney (November 14, 1864- December 31, 1912) was an American businessman and industrialist in the late 19th century, born in Princeton,
Massachusetts.

 He was part of the prominent American Whitney family.

 In 1859, Charles, his brother Levi L. Whitney, and Orville E. Thompson helped lead the large-scale manufacturing of leather boots and shoes in Chicago and were
attributed with successfully running the first factory of its kind there.

 Whitney himself held patents for the manufacture of leather.
</item 16>

<item 17>
Rockefeller Brothers Fund
The Rockefeller Brothers Fund (RBF) is a philanthropic foundation created and run by members of the Rockefeller family.

 It was founded in New York City in 1940 as the primary philanthropic vehicle for the five third-generation Rockefeller brothers: John D. Rockefeller III,
Nelson, Laurance, Winthrop and David.

 It is distinct from the Rockefeller Foundation.

 The Rockefellers are an industrial, political, and banking family that made one of the world's largest fortunes in the oil business during the late 19th and
early 20th centuries.
</item 17>

<item 18>
Alida Rockefeller Messinger
Alida Ferry Rockefeller (born 1948) is an American philanthropist.

 She is the youngest daughter of John Davison Rockefeller III (1906–1978) and Blanchette Ferry Hooker (1909–1992), and a fourth-generation member of the
Rockefeller family.

 Her brother is former Senator John Davison "Jay" Rockefeller IV (born 1937).

 According to an account in "The New York Times", Alida was only five years old when her father began to teach her about philanthropy.

 She said:
</item 18>

<item 19>
JPMorgan Chase
JPMorgan Chase & Co. is a U.S. multinational banking and financial services holding company headquartered in New York City.

 It is the largest bank in the United States, the world's sixth largest bank by total assets, with total assets of US$2.5 trillion, and the world's second most
valuable bank by market capitalization, after ICBC.

 It is a major provider of financial services, and according to "Forbes" magazine is the world's sixth largest public company based upon a composite ranking.

 The hedge fund unit of JPMorgan Chase is the second largest hedge fund in the United States.

 The company was formed in 2000, when Chase Manhattan Corporation merged with J.P. Morgan & Co.
</item 19>

<item 20>
Allen Klein
Allen Klein (December 18, 1931 July 4, 2009) was an American businessman, music publisher, writers' representative, filmmaker and record label executive, most
noted for his tough persona and aggressive, innovative negotiation tactics, many of which established higher industry standards for compensating recording
artists.

 He founded ABKCO Music & Records Incorporated.

 Klein revolutionized the income potential of recording artists, who previously had been routinely victimized by onerous record company contracts.

 He first scored massive monetary and contractual windfalls for Buddy Knox and Jimmy Bowen, one-hit rockabillies of the late 1950s, then parlayed his early
successes into a position managing Sam Cooke, and eventually managed the Beatles and the Rolling Stones simultaneously, along with many other artists, becoming
one of the most powerful individuals in the music industry during his era.
</item 20>
=== END ITEM id=1bfc13491a0f066d ===

=== ITEM id=404ad64e7b97b873 ===
Gold sentences and facts:
Sentence 0: Philippe Petit ( French pronunciation : ​ ( filip pəti ) ; born 13 August 1949 ) is a French high - wire artist who gained fame for his high - wire walk between the Twin Towers of the World Trade Center in New York City , on the morning of August 7 , 1974 as well as his high wire walk between the Notre Dame cathedral in Paris , 1971 . For his unauthorized feat 400 metres ( 1,000 feet ) above the ground -- which he referred to as `` le coup '' -- he rigged a 200 - kilogram ( 440 - pound ) cable and used a custom - made 8 - metre ( 30 - foot ) long , 25 - kilogram ( 55 - pound ) balancing pole . He performed for 45 minutes , making eight passes along the wire . The following week , he celebrated his 25th birthday . All charges were dismissed in exchange for him doing a performance in Central Park for children .
  Fact 0.0: Philippe Petit is French.
  Fact 0.1: Philippe Petit was born on 13 August 1949.
  Fact 0.2: Philippe Petit is a high-wire artist.
  Fact 0.3: Philippe Petit gained fame for his high-wire walk between the Twin Towers of the World Trade Center in New York City.
  Fact 0.4: Philippe Petit's Twin Towers walk took place on the morning of 7 August 1974.
  Fact 0.5: Philippe Petit made a high-wire walk between the Notre Dame cathedral in Paris in 1971.
  Fact 0.6: Philippe Petit's feat was unauthorized.
  Fact 0.7: Philippe Petit's feat took place 400 metres (1,000 feet) above the ground.
  Fact 0.8: Philippe Petit referred to the feat as 'le coup'.
  Fact 0.9: Philippe Petit rigged a 200-kilogram (440-pound) cable.
  Fact 0.10: Philippe Petit used a custom-made balancing pole.
  Fact 0.11: The balancing pole was 8 metres (30 feet) long.
  Fact 0.12: The balancing pole weighed 25 kilograms (55 pounds).
  Fact 0.13: Philippe Petit performed for 45 minutes.
  Fact 0.14: Philippe Petit made eight passes along the wire.
  Fact 0.15: Philippe Petit celebrated his 25th birthday the following week.
  Fact 0.16: All charges against Philippe Petit were dismissed.
  Fact 0.17: The charges were dismissed in exchange for Philippe Petit doing a performance in Central Park for children.

Retrieved items:
<item 1>
French high-wire artist Philippe Petit (born 1949) became famous for secretly crossing between New York’s World Trade Center towers in 1974, making eight trips
over 45 minutes while walking, dancing and lying on the wire. Earlier, he walked between Notre-Dame’s towers; later feats included a 700-metre Eiffel Tower
cable walk before 250,000 people in 1989. He created performances at landmarks worldwide, lectured and taught, wrote books, and
</item 1>

<item 2>
“Philippe Petit MSA – The Man Who Walked Between the Towers” was co-produced by Michael Sporn Animation and Weston Woods Studios. Philippe Petit’s signature
appears in 1980s photographs of his high-wire crossing between the Twin Towers. The material also references his TED2012 talk, “The Journey Across the High
Wire,” filmed in March and posted in May 2012; the cited Wikipedia link is incomplete.
</item 2>

<item 3>
Philippe Petit honored those killed and urged rebuilding the Twin Towers, promising to walk between them again in celebration. They were replaced by a different
complex, making such a return impossible. His honors include the James Park Morton Interfaith Award, Streb Action Maverick Award, and Byrdcliffe Award. A
performance list mentions his 1971 Vallauris walk for Pablo Picasso’s 90th birthday and a Notre Dame Cathedral entry; the section warns that citations are
needed.
</item 3>

<item 4>
For his Twin Towers walk, Philippe Petit studied tower sway, wind and weather effects on the wire, and how to rig a 200-foot steel cable across the 138-foot
gap, 1,368 feet above ground. He repeatedly visited New York to survey conditions, rented a helicopter with photographer Jim Moore for aerial photos, and
planned covert access and equipment transport. Jean-François and Jean-Louis helped him practice in France and with final rigging and photography; juggler
Francis Brunn funded
</item 4>

<item 5>
Philippe Petit
Office workers , construction crews and policemen cheered him on . Planning ( edit ) Petit conceived his `` coup '' when he was 18 , when he first read about
the proposed construction of the Twin Towers and saw drawings of the project in a magazine , which he read while sitting at a dentist 's office in 1968 . Petit
was seized by the idea of performing there , and began collecting articles on the Towers whenever he could . What was called the `` artistic crime of the
century '' took Petit six years of planning , during which he learned everything he could about the buildings and their construction . In the same period , he
began to perform high wire walking at other famous places . Rigging his wire secretly , he performed as a combination of circus act and public display . In 1971
, he performed his first such walk between the towers of the cathedral of Notre Dame de Paris , while priests were simultaneously being ordained inside the
building . In 1973 , he walked a wire rigged between the two north pylons of the Sydney Harbour Bridge , in Sydney , Australia .
</item 5>

<item 6>
Philippe Petit
The Port Authority of New York and New Jersey gave Petit a lifetime pass to the Twin Towers ' Observation Deck . He autographed a steel beam close to the point
where he began his walk . Petit 's high - wire walk is credited with bringing the Twin Towers much needed attention and even affection , as they initially had
been unpopular . Critics such as historian Lewis Mumford had regarded them as ugly and utilitarian in design , and too large a development for the area . The
Port Authority was having trouble renting out all of the office space . Mordicai Gerstein wrote and illustrated a children 's book , The Man Who Walked Between
The Towers ( 2003 ) , which won a Caldecott Medal for his art . It was adapted and produced as an animated short film by the same title , directed by Michael
Sporn and released in 2005 , which won several awards . The documentary film Man on Wire ( 2008 ) by UK director James Marsh is about Petit and his 1974 WTC
performance ; it won both the World Cinema Jury and Audience awards at the Sundance Film Festival 2008 .
</item 6>

<item 7>
Philippe Petit, a French high-wire artist, secretly rigged a cable between the World Trade Center’s Twin Towers and walked across it in 1974. The references
document the feat and his career through news and magazine articles, the documentary *Man on Wire*, his memoir *To Reach the Clouds*, and material on other
performances, including at Notre Dame and Sydney Harbour Bridge.
</item 7>

<item 8>
The references cover Philippe Petit’s 1974 tightrope walk between the World Trade Center towers and later interviews and articles, including appearances on *The
Colbert Report* and NPR, a *New York Times* report, and coverage of the documentary *Man on Wire*. External resources include Columbia Artists Management,
Wikimedia Commons, and “The Man Who Walked Between the Towers.”
</item 8>

<item 9>
Philippe Petit
In planning for the Twin Towers walk , Petit had to learn how to accommodate such issues as the swaying of the high towers due to wind , which was part of their
design ; effects of wind and weather on the wire at that height , how to rig a 200 ft ( 61 m ) steel cable across the 138 ft ( 42 m ) gap between the towers (
at a height of 1,368 ft ( 417 m ) ) , and how to gain entry with his collaborators , first to scope out the conditions and lastly , to stage the project . They
had to get heavy equipment to the rooftops . He traveled to New York on numerous occasions to make first - hand observations . Since the towers were still under
construction , Petit and one of his collaborators , New York - based photographer Jim Moore , rented a helicopter to take aerial photographs of the buildings .
Jean - François and Jean - Louis helped him practice in a field in France , and accompanied him to take part in the final rigging of the project , as well as to
photograph it . Francis Brunn , a German juggler , provided financial support for the proposed project and its planning .
</item 9>

<item 10>
Philippe Petit
I learned the backward somersault , the front somersault , the unicycle , the bicycle , the chair on the wire , jumping through hoops . But I thought , `` What
is the big deal here ? It looks almost ugly . '' So I started to discard those tricks and to reinvent my art . In June 1971 , Petit secretly installed a cable
between the two towers of Notre Dame de Paris . On the morning of June 26 , 1971 , he `` juggled balls '' and `` pranced back and forth '' as the crowd below
applauded . World Trade Center walk ( edit ) Before his Twin Towers walk , Petit was known to New Yorkers for his frequent tightrope - walking performances and
magic shows in the parks of New York , especially Washington Square Park . Petit 's most famous performance was in August 1974 , conducted on a wire between the
roofs of the Twin Towers of the World Trade Center in Manhattan , a quarter mile above the ground . He performed for 45 minutes , making eight passes along the
wire , during which he walked , danced , lay down on the wire , and saluted watchers from a kneeling position .
</item 10>

<item 11>
Philippe Petit
The New York Times . Retrieved 18 April 2008 . Combining the cunning of a second - story man with the nerve of an Evel Knievel , a French high - wire artist
sneaked past guards at the World Trade center , ran a cable between the tops of its twin towers and tightrope - walked across it yesterday morning . ^ Jump up
to : Marsh , James ( Director ) ( 2008 ) . Man on Wire ( Documentary ) . Jump up ^ Tomkins , Calvin , `` The Man Who Walks on Air , '' New Yorker Magazine ,
1999 , excerpted in Life Story , by David Remnick , Modern Library Paperback edition , 2001 . Jump up ^ `` Sneaky Juggler Has Ball Up In Sky At Notre Dame '' .
The Ogden - Standard Examiner ( AP story ) . June 27 , 1971 . p. 1 . Jump up ^ `` WGBH American Experience . New York : The Center of the World - PBS '' . Jump
up ^ Man On Wire DVD , `` Philippe Petit 's Sydney Harbor Bridge Crossing '' bonus feature .
</item 11>

<item 12>
French high-wire artist Philippe Petit spent six years planning a secret 1974 walk between New York’s Twin Towers. He surveyed the buildings, studied wind and
sway, practiced earlier walks at Notre-Dame and Sydney Harbour Bridge, and used disguises and forged IDs to smuggle in equipment and rig a 200-foot cable across
the 138-foot gap, 1,368 feet above ground. On August 7, he walked, danced, and knelt across it eight times over 45
</item 12>

<item 13>
Philippe Petit
Among those who have associated with some of his projects are such artists as : Mikhail Baryshnikov , Werner Herzog , Annie Leibovitz , Miloš Forman , Volker
Schlöndorff , Twyla Tharp , Peter Beard , Marcel Marceau , Paul Auster , Paul Winter , Debra Winger , Robin Williams and Sting . Director James Signorelli
assisted with the creation of the book To Reach the Clouds ( 2002 ) , about the Twin Towers walk . In the book , Petit not only wrote about his spectacular feat
, and the events of his life which led up to it , but also expressed his feelings following the September 11 attacks during which the Twin Towers were destroyed
. He wrote that on that morning , `` My towers became our towers . I saw them collapse -- hurling , crushing thousands of lives . Disbelief preceded sorrow for
the obliteration of the buildings , perplexity descended before rage at the unbearable loss of life . ''
</item 13>

<item 14>
Philippe Petit’s 1974 walk between the Twin Towers inspired numerous works: songs by Ste van Holm, The Low Anthem, Cormorant, Howard Moss, and The Script;
Incubus used his image for its 2011 album *If Not Now, When?*; and Colum McCann’s novel *Let the Great World Spin* opens with the walk. Further reading includes
Mordicai Gerstein’s *The Man Who Walked Between the Towers*.
</item 14>

<item 15>
Philippe Petit’s 1974 tightrope walk between the World Trade Center towers inspired books, films, music, and art. James Marsh’s award-winning 2008 documentary
*Man on Wire* and Robert Zemeckis’s 2015 film *The Walk* retold the feat; it also inspired U2’s “Stand Up Comedy,” a New Yorker anniversary cover, and
children’s works. Petit’s books include *Funambule*, *Two Towers, I Walk*, *
</item 15>

<item 16>
Philippe Petit
Besides paying tribute to those who were killed , Petit also called for a rebuilding of the towers , promising that `` When the towers again twin - tickle the
clouds , I offer to walk again , to be the expression of the builders ' collective voice . Together , we will rejoice in an aerial song of victory . ''
Notwithstanding Petit 's wishes , the Twin Towers were eventually replaced by a different complex of buildings , thus precluding the possibility of Petit ( or
anyone else ) repeating a similar feat at the World Trade Center site . Legacy and honors ( edit ) James Park Morton Interfaith Award Streb Action Maverick
Award The Byrdcliffe Award Works and performances ( edit ) Major high - wire performances ( edit ) This section does not cite any sources . Please help improve
this section by adding citations to reliable sources . Unsourced material may be challenged and removed . ( August 2017 ) ( Learn how and when to remove this
template message ) Year Walk Location Notes 1971 Vallauris Vallauris , Alpes - Maritimes , France performance for artist Pablo Picasso 's 90th birthday Notre
Dame Cathedral Notre Dame Cathedral Paris ,
</item 16>

<item 17>
Philippe Petit
MSA - The Man Who Walked Between The Towers . Co-produced by Michael Sporn Animation and Weston Woods Studios Philippe Petit Signature visible in the 1980s
photos of Philippe Petit crossing the Twin Towers along with others Philippe Petit : The journey across the high wire , TED2012 , Filmed Mar 2012 , Posted May
2012 . Retrieved from `` https://en.wikipedia.org/w/index.
</item 17>

<item 18>
After Philippe Petit’s 1974 high-wire walk between the Twin Towers, the Port Authority gave him a lifetime observation-deck pass, and he signed a nearby steel
beam. His performance helped popularize the initially disliked towers, criticized as ugly, oversized, and difficult to rent. It inspired Mordicai Gerstein’s
2003 Caldecott-winning picture book and a 2005 award-winning animated film. James Marsh’s 2008 documentary *Man on Wire* won both the
</item 18>

<item 19>
French high-wire artist Philippe Petit discovered magic and juggling young, began tightrope walking at 16, and developed his street act in Paris before
performing in New York. His World Trade Center wire walk lasted 45 minutes and included eight passes; charges were dismissed in exchange for a Central Park
performance for children. He later lived in New York, taught workshops, and performed internationally. His feat inspired the award-winning documentary *Man on
Wire* (2008) and the film *The Walk
</item 19>

<item 20>
At 18, Philippe Petit became fascinated by the proposed Twin Towers after seeing their plans in a magazine at a dentist’s office in 1968. He spent six years
studying the buildings and planning his secret high-wire walk, while honing his skills through public performances. In 1971, he walked between Notre-Dame’s
towers during priestly ordinations; in 1973, he crossed a wire between the north pylons of Sydney Harbour Bridge. Office workers, construction crews, and
</item 20>
=== END ITEM id=404ad64e7b97b873 ===

=== ITEM id=493d07c3106b5f3b ===
Gold sentences and facts:
Sentence 0:  It consists of three shots, two Sourz Apple and one Cherry Brandy.
  Fact 0.0: The described drink consists of three shots.
  Fact 0.1: The described drink has two shots of Sourz Apple.
  Fact 0.2: The described drink has one shot of Cherry Brandy.
Sentence 1:  Each shot is taken from an average shot glass which is around 1.5 ounces (roughly 45 ml).
  Fact 1.0: Each shot is taken from an average shot glass.
  Fact 1.1: An average shot glass holds around 1.5 ounces (roughly 45 ml).
Sentence 2: The flaming volcano is a large tropical group cocktail made of rum, brandy, pineapple juice, orange juice, almond syrup, and sometimes other ingredients.
  Fact 2.0: The flaming volcano is a large tropical group cocktail.
  Fact 2.1: The flaming volcano is made of rum, brandy, pineapple juice, orange juice and almond syrup.
  Fact 2.2: The flaming volcano is sometimes made with other ingredients.
Sentence 3:  It is usually a multi-user drink, served to a group in a special, ritual vessel known as a volcano bowl, which is a decorative ceramic bowl (typically of about 32 USoz capacity) designed with a rising central hub feature usually resembling a crude volcano cone.
  Fact 3.0: The flaming volcano is usually a multi-user drink.
  Fact 3.1: The flaming volcano is served to a group in a special ritual vessel known as a volcano bowl.
  Fact 3.2: A volcano bowl is a decorative ceramic bowl.
  Fact 3.3: A volcano bowl typically has a capacity of about 32 USoz.
  Fact 3.4: A volcano bowl is designed with a rising central hub feature.
  Fact 3.5: The rising central hub feature of a volcano bowl usually resembles a crude volcano cone.

Retrieved items:
<item 1>
Man-eating tree
Man-eating tree can refer to any of the various legendary carnivorous plants large enough to kill and consume a person or other large animal.

 The carnivorous plant with the largest known traps is probably Nepenthes rajah, which produces pitchers up to 41 cm tall with a volume up to 3.5 l .

 The pitcher of this species are designed to trap arthropods.

 However, the same bait may also attract rodents like the summit rat ("Rattus baluensis") and the Mountain treeshrew ("Tupaia montana").

 Only very rarely will the rodents fall into the large pitchers of this species.

 Other large carnivorous plants that have similar properties include Nepenthes robcantleyi and Nepenthes attenboroughi.
</item 1>

<item 2>
Alpine National Park (Victoria): 646,000 ha, Australia’s largest; includes Mount Bogong (1,986 m), borders Kosciuszko NP, and joined the Australian National
Heritage List in 2008. Tweed Volcano: 23-million-year-old NSW shield volcano; erosion formed the Southern Hemisphere’s largest caldera. Barry Way: remote 170-km
alpine route from Jindabyne to Buchan, partly unsealed and seasonally hazardous. Broken Hill
</item 2>

<item 3>
The entries cover foods, drinks, customs, and folklore. Apple dumplings are baked pastry-wrapped apples; mulling spices flavor warm seasonal drinks such as
mulled wine and Finnish glögi. Cocktails include Flaming Volcano (a rum-and-brandy tropical group drink served in an ignited volcano bowl), Flaming Doctor
Pepper, Apple-Kneel, and Blue Lagoon; flaming drinks use lit high-proof alcohol for spectacle or flavor. Other topics include Finland’s Christmas feast, the
fire
</item 3>

<item 4>
Valentina (hot sauce)
Valentina is a brand of pourable hot sauce manufactured by Salsa Tamazula, a company in Guadalajara, Mexico.

 It is typically sold in 12.5-ounce and very large (one-liter or 34-ounce) glass bottles, with a flip-top cap permanently attached to the bottle (the cap does
not unscrew).

 The sauce, and the parent company's Tamazula hot sauce, are made with puya chilis from Jalisco state – similar to the Guajillo chili and known by the name
"guajillo puya" – is described as thicker than Tabasco sauce and less vinegary, with more chile flavor.

 Valentina comes in two varieties, hot and extra hot, and the sauce is known for its use on tacos and its taste, as opposed to only for its heat.

 Valentina's ingredients are water, chili peppers, vinegar, salt, spices and sodium benzoate (as a preservative).
</item 4>

<item 5>
Feuerzangenbowle
Feuerzangenbowle (] ) is a traditional German alcoholic drink for which a rum-soaked sugarloaf is set on fire and drips into mulled wine.

 It is often part of a Christmas or New Year's Eve tradition.

 The name translates literally to "fire-tongs punch".
</item 5>

<item 6>
Cay (volcano)
Cay is a stratovolcano in the South Volcanic Zone of the Andes in Aysén del General Carlos Ibáñez del Campo Region, Chile.

 The volcano is located 15 km northeast of the larger Maca Volcano and about 230 km of the Chile Trench at the intersection of NW-SE and NE-SW faults of the
Liquiñe-Ofqui Fault Zone.

 The volcano is composed from basalt and dacite and there is no evidence of Holocene activity.

 Below 1000m, several parasitic cones lie on the southwest flank of the volcano.
</item 6>

<item 7>
Valentina, made in Guadalajara from Jalisco puya chiles, is thick, mildly vinegary, and sold hot/extra-hot; Tabasco uses tabasco peppers, vinegar, and salt.
Crystal is a medium-heat Louisiana sauce exported widely. North Carolina’s Texas Pete is mild, with hotter, garlic, sriracha, and Mexican-style variants. Puerto
Rican pique steeps peppers in vinegar; Bahamian/Key West Old Sour ferments lime juice and salt
</item 7>

<item 8>
Volcanic bomb
A volcanic bomb is a mass of molten rock (tephra) larger than 64 mm (2.5 inches) in diameter, formed when a volcano ejects viscous fragments of lava during an
eruption.

 They cool into solid fragments before they reach the ground.

 Because volcanic bombs cool after they leave the volcano, they are extrusive igneous rocks.

 Volcanic bombs can be thrown many kilometres from an erupting vent, and often acquire aerodynamic shapes during their flight.

 Bombs can be extremely large; the 1935 eruption of Mount Asama in Japan expelled bombs measuring 5–6 m in diameter up to 600 m from the vent.

 Volcanic bombs are a significant volcanic hazard, and can cause severe injuries and death to people in an eruption zone.

 One such incident occurred at Galeras volcano in Colombia in 1993; six people near the summit were killed and several seriously injured by lava bombs when the
volcano erupted unexpectedly.
</item 8>

<item 9>
Blue Lagoon (cocktail)
Blue Lagoon is a popular summer cocktail featuring blue Curaçao.
</item 9>

<item 10>
Flaming volcano
The flaming volcano is a large tropical group cocktail made of rum, brandy, pineapple juice, orange juice, almond syrup, and sometimes other ingredients.

 It is usually a multi-user drink, served to a group in a special, ritual vessel known as a volcano bowl, which is a decorative ceramic bowl (typically of about
32 USoz capacity) designed with a rising central hub feature usually resembling a crude volcano cone.

 The cone includes a second, much smaller central pit or "crater" which is partially filled with rum or other flammable high-alcohol liquor.

 The "crater" liquor is then ignited, creating a mild volcanic ambience with its central blue flame.
</item 10>

<item 11>
Tweed Volcano
Tweed Volcano is a partially eroded Early Miocene shield volcano located in northeastern New South Wales, which formed when this region of Australia passed over
the East Australia hotspot around 23 million years ago.

 Mount Warning, Lamington Plateau and the Border Ranges between New South Wales and Queensland are among the remnants of this volcano that was originally over
100 km in diameter and nearly twice the height of Mount Warning today, at 1156 m .

 Despite its size, Tweed Volcano was not a supervolcano; other shield volcanoes - such as on Hawaii - are much larger.

 In the 23 million years since the volcano was active, erosion has been extensive, forming a large erosion caldera around the volcanic plug of Mount Warning.

 Its erosion caldera is the largest in the Southern Hemisphere.
</item 11>

<item 12>
Apple-Kneel
The Apple-Kneel is a cocktail.

 It consists of three shots, two Sourz Apple and one Cherry Brandy.

 Each shot is taken from an average shot glass which is around 1.5 ounces (roughly 45 ml).

 Firstly, you put two shots of Sourz Apple into a glass and then put in one shot of Cherry Brandy in and mix.

 It is customary to sip this cocktail.

 It can be served 'neat' or 'on the rocks'.
</item 12>

<item 13>
Grizzly River Run
Grizzly River Run is located at Disney California Adventure at the Disneyland Resort in Anaheim, California.

 It is similar to Kali River Rapids in Disney's Animal Kingdom but distinctive as the rafts are engineered to spin as they descend chutes.

 The attraction's name comes from Grizzly Peak, the bear shaped mountain that the rapids flow around.

 It was designed by Walt Disney Imagineering and constructed by Intamin.
</item 13>

<item 14>
Volcano bowl
Volcano bowls are ceramic drinkware originally associated with mid-20th century American tiki bars and tropical-themed restaurants.

 Drinks served in volcano bowls are typically rum-based, mixed with tropical fruit juices and other liquors such as brandy, vodka, and triple sec, and garnished
with fruit.

 The Flaming Volcano cocktail is especially associated with this drinkware.
</item 14>

<item 15>
Anigozanthos flavidus
Anigozanthos flavidus is a species of plant found in Southwest Australia.

 It is member of the Haemodoraceae family.

 It is commonly known as the tall, yellow, or evergreen, kangaroo paw.

 The specific epithet, "flavidus", refers to the yellow flowers of this plant.
</item 15>

<item 16>
Hotlum Glacier
The Hotlum Glacier is a glacier situated on the northeast flank of Mount Shasta, in the US state of California.

 It is the largest and most voluminous glacier in California, although not as thick or long as the nearby Whitney Glacier.

 The Hotlum Glacier flows from a large cirque on the northeast side of Mount Shasta's main summit below the Hotlum Headwall at roughly 13600 ft .

 It flows northeastward down the steep slope, forming three lobes which terminate near 10400 ft .
</item 16>

<item 17>
Flaming beverage
Flaming beverages include cocktails and other mixed drinks that contain flammable, high-proof alcohol, which is ignited prior to consumption.

 The alcohol may be an integral part of the drink, or it may be floated as a thin layer across the top of the drink.

 The flames are mostly for dramatic flair.

 However, in combination with certain ingredients, the flavor of the drink is altered.

 Some flavors are enhanced, and it may impart a toasted flavor to some drinks.
</item 17>

<item 18>
The material surveys wildlife and ecological traits, including butterflies, moths, birds, ticks, orchids, and Cretaceous herbivores; restaurant chains spanning
global fast food and regional cuisines; and hot sauces from Valentina and Tabasco to Puerto Rican pique. It also covers apple dumplings, mulling spices, Finnish
Christmas traditions, and cocktails such as Flaming Volcano and Blue Lagoon, noting the spectacle of flaming drinks.
</item 18>

<item 19>
Flaming Moe's
"Flaming Moe's" is the tenth episode of "The Simpsons"' third season.

 It first aired on the Fox network in the United States on November 21, 1991.

 In the episode, Homer tells Moe Szyslak of a secret alcoholic cocktail that includes cough medicine and fire that he calls "Flaming Homer".

 Moe steals the recipe from Homer, renames the drink the "Flaming Moe" and begins selling it at his tavern.

 The drink is a success and boosts business and patronage, but Homer is angry at Moe for his betrayal, and seeks revenge.
</item 19>

<item 20>
Flaming Doctor Pepper
A Flaming Doctor Pepper is a flaming cocktail said to taste like the soft drink Dr Pepper, although Dr Pepper is not one of its ingredients.
</item 20>
=== END ITEM id=493d07c3106b5f3b ===
