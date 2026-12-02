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

=== ITEM id=252e4e3f87047ec4 ===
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
Qaumi Taranah
Retrieved 1 September 2016 . Jump up ^ National Anthem. http://anisshakur.tripod.com/id129.html Jump up ^ Michael Jamieson Bristow , National-Anthems.org . ``
Forty National Anthems '' . Retrieved 2006 - 04 - 12 . ^ Jump up to : Aqeel Abbas Jafari ( 2010 ) . Pakistan Chronicle ( in Urdu ) ( 1st ed . ) . 94 / 1 , 26th
St. , Ph. 6 , D.H.A. , Karachi , Pakistan : Wirsa Publishers . p. 42 . ISBN 9789699454004 . ^ Jump up to : `` National Anthem '' . Ministry of Information and
Broadcasting , Government of Pakistan . Archived from the original on 2007 - 10 - 26 . Retrieved 2007 - 11 - 29 . Jump up ^ Mazhar Iqbal , Mazhar.dk . `` Ahmad
Rushdi '' . http://mazhar.dk/film/singers/ahmadrushdi/ .
</item 1>

<item 2>
Qaumi Taranah
Jump up ^ `` Pakistan reclaims anthem singing record '' . The News . Retrieved 2013 - 01 - 31 . Jump up ^ `` Pakistan Record Broken '' . Guinness World Records
. Retrieved 2014 - 03 - 26 . Jump up ^ Rafay Mahmood ( 4 July 2017 ) . `` Exclusive : Coke Studio 10 's line - up will leave you starstruck '' . The Express
Tribune . Retrieved 4 July 2017 . Jump up ^ Coke Studio ( 4 August 2017 ) . `` The National Anthem of Pakistan '' . Retrieved 4 August 2017 -- via YouTube .
Jump up ^ `` Indian group sings a stirring version of Pakistan 's national anthem as Independence Day gift . Watch video '' . http://www.hindustantimes.com/.
2017 - 08 - 13 . Retrieved 2017 - 08 - 15 . External link in work = ( help ) Jump up ^ `` Mash - up combines Pakistan and India 's anthems to make a viral hit
'' . BBC News .
</item 2>

<item 3>
National Assembly of Pakistan
( 32 ) MQM ( 24 ) JI ( 4 ) PkMAP ( 3 ) ANP ( 2 ) PML -- Q ( 2 ) AJIP ( 1 ) AML ( 1 ) APML ( 1 ) BNP ( 1 ) PML -- Z ( 1 ) QWP ( 1 ) Ind ( 10 ) Elections Voting
system Mixed member majoritarian ( First past the post for most seats , 60 seats reserved for women and 10 seats reserved for religious minorities by
proportional representation ) Last election 11 May 2013 Meeting place Parliament House , Islamabad Website www.na.gov.pk The Pakistani National Assembly ( Urdu
: قومی اسمبلئ پاکستان ‬ ‎ -- Qaumī Asimbli'e Pākistān ) ; is the lower house of the bicameral Majlis - e-Shura , which also comprises the President of Pakistan
and Senate ( upper house ) . The National Assembly and the Senate both convene at Parliament House in Islamabad .
</item 3>

<item 4>
National Assembly of Pakistan
Education institutions Feudalism Gender discrimination Healthcare hospitals Human rights LGBT Marriage Media Naming List of Pakistanis Prostitution Religion
Social clubs Time Urbanisation Women Demographics Diaspora Ethnicity Immigration Languages Urdu Arts Architecture Cinema films Dance Festivals Folklore
Literature Mushaira Music Philosophy Textiles Theatre Lifestyle Clothing Shalwar kameez Mehndi Cuisine Etiquette Gun culture Nationalism flags public holidays
songs symbols Sports Athletics Baseball Boxing Cricket Cycling Field hockey Football Gilli - danda Golf Kabaddi Motorsport Marathon ( Lahore ) Olympics
Paralympics Polo Rugby Squash Swimming Tennis Places Botanical gardens Cemeteries Churches Forts Gurdwaras Hindu temples Libraries Mausolea and shrines Mosques
Museums Parks Stadiums World Heritage Sites Zoos Portal Commons ( hide ) Constituencies of National Assembly of Pakistan National Assembly seats by Province
National Assembly constituencies from Khyber Pakhtunkhwa ( NA - 1 to NA - 35 ) NA - 1 ( Peshawar - I ) NA - 2 ( Peshawar - II ) NA - 3 ( Peshawar - III ) NA - 4
( Peshawar - IV ) NA - 5 ( Nowshera -
</item 4>

<item 5>
Qaumi Taranah
1954 -- Officially adopted as the national anthem and broadcast for the first time on Radio Pakistan on 13 August 1955 -- Sung by 11 famous Pakistani singers
including Ahmad Rushdi , Shamim Bano , Kokab Jehan , Rasheeda Begum , Najam Ara , Naseema Shaheen , Zwar Hussain , Akhtar Abbas , Ghulam Dastgir , Anwar Zaheer
and Akhtar Wassi 1996 -- Rendered in electric guitar for the first time by Pakistani rock band Junoon in their album Inquilaab 2009 -- Rendered as an acoustic
instrumental for the first time by Pakistani musician Jehangir Aziz Hayat 2011 -- On 14 August , 5,857 people gathered in a stadium in Karachi to sing the Qaumi
Taranah and set a new world record for most people gathered to sing a national anthem simultaneously . 2012 -- On 20 October , 42,813 people gathered in a
stadium in Lahore to sing the Qaumi Taranah and set a new world record for most people gathered to sing a national anthem simultaneously , which was certified
by Guinness World Records .
</item 5>

<item 6>
Qaumi Taranah
BBC News . 2017 - 08 - 14 . Retrieved 2017 - 08 - 15 . Jump up ^ `` Indian A capella group sings Pakistan 's national anthem on 71st Independence Day '' .
Firstpost. 2017 - 08 - 14 . Retrieved 2017 - 08 - 15 . Jump up ^ Staff , Images ( 2017 - 08 - 12 ) . `` Indians sing the Pakistani national anthem as a gift for
our Independence Day '' . Images . Retrieved 2017 - 08 - 15 . External links ( edit ) This article contains Urdu text . Without proper rendering support , you
may see unjoined letters running left to right or other symbols instead of Urdu script . Wikimedia Commons has media related to : Qaumi Taranah ( category ) Pak
Sar Zameen Shad Bad Lyrics Pakistan : Qaumī Tarānah -- Audio of the national anthem of Pakistan , with information and lyrics Ministry of Information and
Broadcasting , Government of Pakistan . `` National Anthem '' . Archived from the original on 2007 - 10 - 26 .
</item 6>

<item 7>
Qaumi Taranah
Qaumi Taranah - wikipedia Qaumi Taranah Jump to : navigation , search Qaumi Taranah قومی ترانہ English : National Anthem of Pakistan National Anthem National
anthem of Pakistan Lyrics Hafeez Jullundhri , June 1952 Music Ahmad G. Chagla , 21 August 1949 Adopted 13 August 1954 Relinquished Present Audio sample Qaumi
Taranah ( Instrumental ) file help Ahmad G. Chagla composed the music of the National Anthem of Pakistan in 1949 Ahmed Rushdi recorded the National Anthem of
Pakistan in 1954 The Qaumi Taranah ( Urdu : قومی ترانہ ‬ ‎ , Qaumī Tarānah pronounced ( ˈqɔː. mi ˈt̪ə. rɑː. nɑ ) , lit .
</item 7>

<item 8>
Qaumi Taranah
Contents ( hide ) 1 History 2 Music 3 Lyrics 4 Milestones 5 See also 6 References 7 External links History ( edit ) In early 1948 , A.R. Ghani , a Muslim from
Transvaal , South Africa , offered two prizes of five thousand rupees each for the poet and composer of a new national anthem for the newly independent state of
Pakistan . The prizes were announced through a government press advertisement published in June 1948 . In December 1948 , the Government of Pakistan established
the National Anthem Committee ( NAC ) with the task of coming up with the composition and lyrics for the official national anthem of Pakistan . The NAC was
initially chaired by the Information Secretary , Sheikh Muhammad Ikram , and its members included several politicians , poets and musicians , including Abdur
Rab Nishtar , Ahmad G. Chagla and Hafeez Jullundhri . The NAC encountered early difficulties in finding suitable music and lyrics . When President Sukarno of
Indonesia became the first foreign head of state to visit Pakistan on 30 January 1950 , there was no Pakistani national anthem to be played .
</item 8>

<item 9>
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
</item 9>

<item 10>
Qaumi Taranah
The record was subsequently broken on 26 March 2014 in Bangladesh . 2017 -- The Coke Studio released a collaborative rendition of Qaumi Taranah on 4 August by
the featured artistes , to celebrate the 70 years of Pakistan in the tenth season . 2017 -- An Indian A capella band Voxchord sent an independence gift to the
people of Pakistan by singing Pakistan 's national anthem . It was indeed a surprise for the people of Pakistan . The video was shared by ' Voice of Ram ' -- An
Indo - Pak peace initiative page on Facebook . See also ( edit ) Pakistan portal Tarana - e-Pakistan Dil Dil Pakistan Flag of Pakistan Radio Pakistan State
emblem of Pakistan References ( edit ) ^ Jump up to : `` Information of Pakistan '' . Infopak.gov.pk . Archived from the original on 2007 - 10 - 26 . Retrieved
2013 - 01 - 31 . Jump up ^ `` Death Anniversary of Ahmed Rushdi '' . Duniya News . Retrieved 1 September 2016 . Jump up ^ National Anthem.
</item 10>

<item 11>
Qaumi Taranah
Music ( edit ) The Qaumi Taranah is a melodious and harmonious rendering of a three - stanza composition with a tune based on eastern music but arranged in such
a manner that it can be easily played by foreign bands . The music , composed by the Pakistani musician and composer , Ahmad G. Chagla in 1949 , reflects his
background in both eastern and western music . Twenty - one musical instruments and thirty - eight different tones are used to play the Qaumi Taranah , the
duration of which is 80 seconds . Lyrics ( edit ) The Urdu lyrics , written by the Pakistani Urdu - language poet , Hafeez Jullundhri in 1952 , have commonality
with Persian , making them understandable in both languages . No verse in the three stanza lyrics is repeated . The anthem has heavy Persian poetic vocabulary
and only uses one exclusively Urdu word ' kā ' . Urdu lyrics كشورِ حسين شاد باد ‬ پاک سرزمین شاد باد ‬ ارضِ پاکستان !
</item 11>

<item 12>
National Assembly of Pakistan
631 0.47 % 0 9 National Peoples Party 197,829 0.44 % 0 10 Pakistan Muslim League ( Q ) 1,409,905 3.11 % 0 0 11 Awami National Party 453,057 1.00 % 0 0 12 Qaumi
Watan Party ( Sherpao ) 46,574 0.10 % 0 0 13 Pakistan Muslim League ( Z ) 128,510 0.28 % 0 0 14 National Party 61,148 0.13 % 0 0 15 Awami Muslim League Pakistan
93,046 0.20 % 0 0 16 Awami Jamhuri Ittehad Pakistan 71,175 0.16 % 0 0 17 Balochistan National Party 63,979 0.14 % 0 0 18 All Pakistan Muslim League 54,231 0.12
% 0 0 19 Independents 5,880,658 12.96 % 27 8 0 0 8 Total 45,388,
</item 12>

<item 13>
National Assembly of Pakistan
pakistani.org . Retrieved 6 June 2013 . Jump up ^ `` 14th elected National Assembly 's inaugural session today '' . The News International . 1 June 2013 .
Archived from the original on 5 June 2013 . Retrieved 6 June 2013 . External links ( edit ) Official Website of the National Assembly of Pakistan Constitution
of Pakistan Pakistan topics Basic topics Alphabetical index of topics History Ancient Stone age Soanian Mehrgarh Indus Valley Indo - Iranics Indo - Aryan
Achaemenid Greco - Bactrian Maurya Gandhara Indo - Greek Indo - Scythians Indo - Parthian Kushan Indo - Sassanid Medieval Indo - Hephthalite Kamboja Rai Dynasty
Shahi Pala Solanki Muhammad bin Qasim Ghaznavid Ghurid Mamluk Khalji Tughlaq Sayyid Lodi Timurid Modern Pre-colonial Mughal East India Company Durrani Sikh
Confederacy Sikh Empire First Anglo - Afghan War First Anglo - Sikh War Second Anglo - Sikh War Rebellion Colonial British Raj Second Anglo - Afghan War Durand
Line Third Anglo - Afghan War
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
Sāyah - yi Khudā - yi Ẕū l - jalāl Flag with the star and crescent , The leader of progress and ascent , Dragoman of past , the pride of present ; Soul of the
future ! Shadow of the God of grandeur . The flag of the crescent and star , Leads the way to progress and perfection , Interpreter of our past , glory of our
present , inspiration for our future ! Shade of God , the Glorious and Mighty . Milestones ( edit ) 1947 -- The new state of Pakistan came into being on 14
August . 1949 -- Music for the Qaumi Taranah is composed by the Pakistani musical composer , Ahmad G. Chagla ( running time : 80 seconds ) . 1952 -- Verses
written by the Pakistani poet , Hafeez Jullundhri , are selected from amongst 723 entries .
</item 15>

<item 16>
National Assembly of Pakistan
bicameral legislatures National unicameral legislatures ISNI : 0000 0004 0405 353X GND : 277192 - 5 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=National_Assembly_of_Pakistan&oldid=818577645 '' Categories : National Assembly of Pakistan National lower houses
Parliament of Pakistan Hidden categories : Articles containing Urdu - language text Wikipedia articles with ISNI identifiers Wikipedia articles with GND
identifiers Talk Contents About Wikipedia Languages Deutsch Español Français हिन्दी Bahasa Indonesia עברית 日本 語 پنجابی Polski Русский Simple English Українська
اردو Edit links This page was last edited on 4 January 2018 , at 10 : 28 . Text is available under the Creative Commons Attribution - ShareAlike License ;
additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia
Foundation , Inc. , a non-profit organization . About Wikipedia
</item 16>

<item 17>
Qaumi Taranah
rɑː. nɑ ) , lit . `` National Anthem '' ) , also known as Pāk Sarzamīn ( Urdu : پاک سرزمین ‬ ‎ , pronounced ( ˈpɑːk ˈsər. zə. miːn ) , lit . `` The Sacred Land
'' ) , is the national anthem of Pakistan . Its music was composed by Ahmad G. Chagla in 1949 , preceding the lyrics , which were written by Hafeez Jullundhri
in 1952 . It was officially adopted as Pakistan 's national anthem in August 1954 and was recorded in the same year by eleven major singers of Pakistan
including Ahmad Rushdi , Kaukab Jahan , Rasheeda Begum , Najam Ara , Naseema Shaheen , Zawar Hussain , Akhtar Abbas , Ghulam Dastagir , Anwar Zaheer and Akhtar
Wasi Ali .
</item 17>

<item 18>
Qaumi Taranah
In 1950 , the impending state visit of the Shah of Iran added urgency to the matter and resulted in the Government of Pakistan asking the NAC to submit an
anthem without further delay . The NAC Chairman , then Federal Minister for Education , Fazlur Rahman , asked several poets and composers to write lyrics but
none of the submitted works were deemed suitable . The NAC also examined several different tunes and eventually selected the one presented by Ahmed G. Chagla
and submitted it for formal approval . On 21 August 1949 , the Government of Pakistan adopted Chagla 's tune for the national anthem . The anthem , without
lyrics , was performed for the first time for a foreign head of state on the state visit of the Shah of Iran to Pakistan in Karachi on 1 March 1950 by a
Pakistan Navy band . It was later played for Prime Minister Liaquat Ali Khan during his official visit to the United States on 3 May 1950 . It was played before
the NAC on 10 August 1950 . Official recognition to the national anthem , however , was not given until August 1954 .
</item 18>

<item 19>
Qaumi Taranah
http://mazhar.dk/film/singers/ahmadrushdi/ . Retrieved 2006 - 04 - 12 . Jump up ^ Mazhar Iqbal , Mazhar.dk . `` National Anthem of Pakistan '' . Retrieved 2006
- 04 - 12 . Jump up ^ Information Ministry , Government of Pakistan . `` Basic Facts '' . Retrieved 2006 - 04 - 12 . Jump up ^ ( 1 ) , National Anthem of
Pakistan Jump up ^ ( 2 ) , The National Anthem of Pakistan Jump up ^ ( 3 ) , Switch to Urdu from English as official language a hurdle for Pakistan Jump up ^ (
4 ) , History can not be falsely written and manufactured Jump up ^ ( 5 ) , Pakistan Basic Facts Jump up ^ Pasha , Muhammad A. English Composition ( Part II ) .
Lahore : Command Publications . Jump up ^ `` Pakistan creates new anthem record '' . The Express Tribune . 2011 - 08 - 12 . Retrieved 2012 - 01 - 01 . Jump up ^
`` Pakistan reclaims anthem singing record '' .
</item 19>

<item 20>
Qaumi Taranah
Archived from the original on 2007 - 10 - 26 . Retrieved 2007 - 12 - 09 . National Anthem of Pakistan Pakistan National Songs National symbols of Pakistan Main
symbols Qaumi Taranah ( national anthem ) State emblem of Pakistan Flag of Pakistan Iman , Ittihad , Nazm ( motto ) Lahore Resolution ( national document ) Urdu
( national language ) People Muhammad Ali Jinnah ( Father of the Nation ) Muhammad Iqbal ( National poet ) Fatima Jinnah ( Mother of the Nation ) Other symbols
Cedrus deodara ( national tree ) Chukar partridge ( national bird ) Jasminum officinale ( national flower ) Markhor ( national animal ) Structures Bab -
e-Khyber ( monument ) Faisal Mosque Mazar - e-Quaid ( mausoleum ) Minar - e-Pakistan ( monument ) Pakistan Monument ( monument ) Quaid - e-Azam Residency
National anthems of Asia National Abkhazia Afghanistan Armenia Artsakh ( Nagorno - Karabakh ) Azerbaijan Bahrain Bangladesh Bhutan Brunei Cambodia China Cyprus
East Timor Egypt Georgia India Indonesia Iran Iraq Israel Japan Jordan Kazakhstan North Korea South Korea
</item 20>
=== END ITEM id=252e4e3f87047ec4 ===

=== ITEM id=e6aef0b2fa37a758 ===
Gold sentences and facts:
Sentence 0: We admitted we were powerless over alcohol -- that our lives had become unmanageable . Came to believe that a Power greater than ourselves could restore us to sanity . Made a decision to turn our will and our lives over to the care of God as we understood Him . Made a searching and fearless moral inventory of ourselves . Admitted to God , to ourselves , and to another human being the exact nature of our wrongs . Were entirely ready to have God remove all these defects of character . Humbly asked Him to remove our shortcomings . Made a list of all persons we had harmed , and became willing to make amends to them all . Made direct amends to such people wherever possible , except when to do so would injure them or others . Continued to take personal inventory , and when we were wrong , promptly admitted it . Sought through prayer and meditation to improve our conscious contact with God as we understood Him , praying only for knowledge of His will for us and the power to carry that out . Having had a spiritual awakening as the result of these steps , we tried to carry this message to alcoholics , and to practice these principles in all our affairs .
  Fact 0.0: We admitted we were powerless over alcohol.
  Fact 0.1: We admitted our lives had become unmanageable.
  Fact 0.2: We came to believe that a Power greater than ourselves could restore us to sanity.
  Fact 0.3: We made a decision to turn our will and our lives over to the care of God as we understood Him.
  Fact 0.4: We made a searching and fearless moral inventory of ourselves.
  Fact 0.5: We admitted to God, to ourselves, and to another human being the exact nature of our wrongs.
  Fact 0.6: We were entirely ready to have God remove all these defects of character.
  Fact 0.7: We humbly asked God to remove our shortcomings.
  Fact 0.8: We made a list of all persons we had harmed.
  Fact 0.9: We became willing to make amends to all persons we had harmed.
  Fact 0.10: We made direct amends to such people wherever possible, except when to do so would injure them or others.
  Fact 0.11: We continued to take personal inventory.
  Fact 0.12: When we were wrong, we promptly admitted it.
  Fact 0.13: We sought through prayer and meditation to improve our conscious contact with God as we understood Him.
  Fact 0.14: We prayed only for knowledge of God's will for us.
  Fact 0.15: We prayed only for the power to carry out God's will for us.
  Fact 0.16: Having had a spiritual awakening as the result of these steps, we tried to carry this message to alcoholics.
  Fact 0.17: We tried to practice these principles in all our affairs.
Sentence 1: We admitted we were powerless over alcohol -- that our lives had become unmanageable .
  Fact 1.0: We admitted we were powerless over alcohol.
  Fact 1.1: We admitted our lives had become unmanageable.

Retrieved items:
<item 1>
Twelve-step program
Twelve - step program - wikipedia Twelve - step program Jump to : navigation , search A twelve - step program is a set of guiding principles outlining a course
of action for recovery from addiction , compulsion , or other behavioral problems . Originally proposed by Alcoholics Anonymous ( AA ) as a method of recovery
from alcoholism , the Twelve Steps were first published in the 1939 book Alcoholics Anonymous : The Story of How More Than One Hundred Men Have Recovered from
Alcoholism . The method was adapted and became the foundation of other twelve - step programs . As summarized by the American Psychological Association , the
process involves the following : admitting that one can not control one 's alcoholism , addiction or compulsion ; recognizing a higher power that can give
strength ; examining past errors with the help of a sponsor ( experienced member ) ; making amends for these errors ; learning to live a new life with a new
code of behavior ; helping others who suffer from the same alcoholism , addictions or compulsions .
</item 1>

<item 2>
Twelve-step program
PMID 10883547 . Harris , J. , Best , D. , Gossop , M. , Marshall , J. , Man , L. - H. , Manning , V. ; et al. ( March 2003 ) . `` Prior alcoholics anonymous (
AA ) affiliation and the acceptability of the twelve steps to patients entering UK statutory addiction treatment '' . Journal of Studies on Alcohol . 64 ( 2 ) :
257 -- 261 . PMID 12713200 . CS1 maint : Multiple names : authors list ( link ) Humphreys , K. ( May 2006 ) . `` The trials of Alcoholics Anonymous '' .
Addiction. 101 ( 5 ) : 617 -- 618 . doi : 10.1111 / j. 1360 - 0443.2006. 01447. x . PMID 16669879 . Kurtz , L.F. , & Fisher , M. ( May 2003 ) . `` Twelve - step
recovery and community service '' . Health & Social Work .
</item 2>

<item 3>
Twelve-step program
Auxiliary groups such as Al - Anon and Nar - Anon , for friends and family members of alcoholics and addicts , respectively , are part of a response to treating
addiction as a disease that is enabled by family systems . Adult Children of Alcoholics ( ACA or ACOA ) addresses the effects of growing up in an alcoholic or
otherwise dysfunctional family . Co-Dependents Anonymous ( CoDA ) addresses compulsions related to relationships , referred to as codependency . History ( edit
) For more details on this topic , see History of Alcoholics Anonymous . Alcoholics Anonymous ( AA ) , the first twelve - step fellowship , was founded in 1935
by Bill Wilson and Dr. Robert Holbrook Smith , known to AA members as `` Bill W . '' and `` Dr. Bob '' , in Akron , Ohio . In 1946 they formally established the
twelve traditions to help deal with the issues of how various groups could relate and function as membership grew . The practice of remaining anonymous ( using
only ones first names ) when interacting with the general public was published in the first edition of the AA Big Book .
</item 3>

<item 4>
Twelve-step program
The A.A. Grapevine . Alcoholics Anonymous . 6 ( 6 ) . November 1949 . ISSN 0362 - 2584 . OCLC 50379271 . Jump up ^ Twelve Steps and Twelve Traditions . Hazelden
. February 2002 . ISBN 0 - 916856 - 01 - 1 . OCLC 13572433 . Jump up ^ `` For Anyone New Coming to A.A. ; For Anyone Referring People to A.A '' . Alcoholics
Anonymous World Services , Inc . Archived from the original on 2008 - 01 - 17 . Retrieved June 15 , 2006 . Jump up ^ Vaillant , George E. ( 2002 ) . ``
Singleness of Purpose '' ( PDF ) . About AA : A Newsletter for Professionals ( Fall / Winter ) . Jump up ^ Bill W. ( June 2001 ) . `` Chapter 5 : How It Works
'' . Alcoholics Anonymous ( PDF ) ( 4th ed . ) . Alcoholics Anonymous World Services .
</item 4>

<item 5>
Twelve-step program
The majority of twelve - step programs , however , address illnesses other than substance addiction . For example , the third - largest twelve - step program ,
Al - Anon , assists family members and friends of people who have alcoholism and other addictions . About twenty percent of twelve - step programs are for
substance addiction recovery , the other eighty percent address a variety of problems from debt to depression . It would be an error to assume the effectiveness
of twelve - step methods at treating problems in one domain translates to all or to another domain , therefore readers are directed to relevant sections in each
group 's article . Criticism ( edit ) See also : Alcoholics Anonymous : Criticism , Gamblers Anonymous § Criticism , Narcotics Anonymous § Controversies ,
Gamblers Anonymous : Criticism , Narcotics Anonymous : Controversies , and Overeaters Anonymous : Criticism The criticisms of twelve - step groups are as varied
as the pathologies they address . People have attended twelve - step meetings , only to find success eluded them . Their varied success rate and the belief in a
Higher Power suggested in them , are common criticisms of their universal applicability and efficacy .
</item 5>

<item 6>
Twelve-step program
pp. 431 -- 454 . ISBN 0765702428 . OCLC 301650820 . CS1 maint : Multiple names : authors list ( link ) CS1 maint : Uses editors parameter ( link ) ^ Jump up to
: Coleman P ( 2005 - 12 - 01 ) . `` Privilege and confidentiality in 12 - step self - help programs . Believing the promises could be hazardous to an addict 's
freedom '' . The Journal of Legal Medicine . 26 ( 4 ) : 435 -- 74 . doi : 10.1080 / 01947640500364713 . PMID 16303734 . Jump up ^ Alexander , F. ; Rollins , M.
( 1985 ) . `` Alcoholics Anonymous : the unseen cult '' . California Sociologist . Los Angeles : California State University . 17 ( 1 ) : 33 -- 48 . ISSN 0162 -
8712 . OCLC 4025459 . Jump up ^ Wright , Kevin B. ( 1997 ) .
</item 6>

<item 7>
Twelve-step program
Retrieved September 28 , 2012 . Jump up ^ Bill W. ( April 1946 ) . `` Our A.A. Experience Has Taught Us That : '' . The A.A. Grapevine . Alcoholics Anonymous .
2 ( 11 ) . ISSN 0362 - 2584 . OCLC 50379271 . ^ Jump up to : Kurtz LF , Chambon A ( 1987 ) . `` Comparison of self - help groups for mental health '' . Health &
Social Work . 12 ( 4 ) : 275 -- 83 . PMID 3679015 . ^ Jump up to : Ronel , Natti ( 2000 ) . `` From Self - Help to Professional Care : An Enhanced Application
of the 12 - Step Program '' . The Journal of Applied Behavioral Science . 36 ( 1 ) : 108 -- 122 . doi : 10.1177 / 0021886300361006 . ISSN 1552 - 6879 . OCLC
1783135 .
</item 7>

<item 8>
Twelve-step program
AA , as such , ought never be organized ; but we may create service boards or committees directly responsible to those they serve . Alcoholics Anonymous has no
opinion on outside issues ; hence the AA name ought never be drawn into public controversy . Our public relations policy is based on attraction rather than
promotion ; we need always to maintain personal anonymity at the level of press , radio , and films . Anonymity is the spiritual foundation of all our
traditions , ever reminding us to place principles before personalities . Process ( edit ) In the twelve - step program human structure is symbolically
represented in three dimensions : physical , mental , and spiritual . The problems the groups deal with are understood to manifest themselves in each dimension
. For addicts and alcoholics the physical dimension is best described by the allergy - like bodily reaction resulting in the compulsion to continue using
substances after the initial use . The statement in the First Step that the individual is `` powerless '' over the substance - abuse related behavior at issue
refers to the lack of control over this compulsion , which persists despite any negative consequences that may be endured as a result .
</item 8>

<item 9>
Twelve-step program
Jump up ^ Saulnier , Christine Flynn ( 1996 ) . `` Images of the Twelve - Step Model , and Sex and Love Addiction in an Alcohol Intervention Group for Black
Women '' . Journal of Drug Issues . 26 ( 1 ) : 95 -- 123 . doi : 10.1177 / 002204269602600107 . Jump up ^ Brandsma , Jeffrey M. ; Dicarli , M ( 1976 ) . ``
Toward a More Rational Alcoholics Anonymous '' . Rational Living . 11 ( 1 ) : 35 -- 37 . doi : 10.1016 / j. nuclcard. 2007.06. 118 . ISSN 0034 - 0049 . OCLC
1763461 . PMID 17826317 . ^ Jump up to : Levine , Betsy ; Kellen , Bonnie ( 2000 ) . `` Chapter 18 : Debtors Anonymous and Psychotherapy '' . In Benson , April
Lane . I shop , therefore I am : compulsive buying and search for shelf . pp. 431 -- 454 .
</item 9>

<item 10>
Twelve-step program
Fundamentally , the sponsor has the single purpose of helping the sponsee recover from the behavioral problem that brought the sufferer into twelve - step work
, which reflexively helps the sponsor recover . A study of sponsorship as practiced in Alcoholics Anonymous and Narcotics Anonymous found that providing
direction and support to other alcoholics and addicts is associated with sustained abstinence for the sponsor , but suggested that there were few short - term
benefits for the sponsee 's one - year sustained abstinence rate . Effectiveness ( edit ) See also : Effectiveness of Alcoholics Anonymous , Effectiveness of
Crystal Meth Anonymous , Effectiveness of Gamblers Anonymous , Effectiveness of Narcotics Anonymous , Effectiveness of Neurotics Anonymous , Effectiveness of
Nicotine Anonymous , and Effectiveness of self - help groups for mental health Alcoholics Anonymous is the largest of all the twelve - step programs ( from
which all other twelve - steps programs are derived ) , followed by Narcotics Anonymous ; the majority of twelve - step members are recovering from addiction to
alcohol or other drugs . The majority of twelve - step programs , however , address illnesses other than substance addiction .
</item 10>

<item 11>
Twelve-step program
`` Twelve - step recovery and community service '' . Health & Social Work . 28 ( 2 ) : 137 -- 145 . doi : 10.1093 / hsw / 28.2. 137 . CS1 maint : Multiple names
: authors list ( link ) Lile , B. ( 2003 ) . `` Twelve step programs : An update '' . Addictive Disorders & Their Treatment . 2 ( 1 ) : 19 -- 24 . Morgenstern ,
J. , Bux , D. , Labouvie , E. , Blanchard , K.A. , & Morgan , T.J. ( November 2002 ) . `` Examining mechanisms of action in 12 - step treatment : The role of 12
- step cognitions '' . Journal of Studies on Alcohol . 63 ( 6 ) : 665 -- 672 . PMID 12529066 . CS1 maint : Multiple names : authors list ( link ) Sheehan , T. (
2004 ) . `` Twelve Step Facilitation : A Necessary Treatment for Offenders '' .
</item 11>

<item 12>
Twelve-step program
It is in this spirit that members often identify themselves along with an admission of their problem , often as `` Hi , I 'm ( first name only ) , and I 'm an
alcoholic '' . Sponsorship ( edit ) A sponsor is a more experienced person in recovery who guides the less - experienced aspirant ( `` sponsee '' ) through the
program 's twelve steps . New members in twelve - step programs are encouraged to secure a relationship with at least one sponsor who both has a sponsor and has
taken the twelves steps themselves . Publications from twelve - step fellowships emphasize that sponsorship is a `` one on one '' nonhierarchical relationship
of shared experiences focused on working the Twelve Steps . According to Narcotics Anonymous : Sponsors share their experience , strength , and hope with their
sponsees ... A sponsor 's role is not that of a legal adviser , a banker , a parent , a marriage counselor , or a social worker . Nor is a sponsor a therapist
offering some sort of professional advice . A sponsor is simply another addict in recovery who is willing to share his or her journey through the Twelve Steps .
Sponsors and sponsees participate in activities that lead to spiritual growth .
</item 12>

<item 13>
Twelve-step program
Contents ( hide ) 1 Overview 2 History 3 Twelve Steps 4 Twelve Traditions 5 Process 6 Sponsorship 7 Effectiveness 8 Criticism 8.1 Confidentiality 8.2 Cultural
identity 9 See also 10 References 11 Further reading 11.1 Scholarly publications Overview ( edit ) Twelve - step methods have been adapted to address a wide
range of alcoholism , substance - abuse and dependency problems . Over 200 self - help organizations -- often known as fellowships -- with a worldwide
membership of millions -- now employ twelve - step principles for recovery . Narcotics Anonymous was formed by addicts who did not relate to the specifics of
alcohol dependency . Demographic preferences related to the addicts ' drug of choice has led to the creation of Cocaine Anonymous , Crystal Meth Anonymous and
Marijuana Anonymous . Behavioral issues such as compulsion for , and / or addiction to , gambling , crime , food , sex , hoarding , debting and work are
addressed in fellowships such as Gamblers Anonymous , Overeaters Anonymous , Sexaholics Anonymous and Debtors Anonymous .
</item 13>

<item 14>
Twelve-step program
Sponsors and sponsees participate in activities that lead to spiritual growth . Experiences in the program are often shared by outgoing members with incoming
members . This rotation of experience is often considered to have a great spiritual reward . These may include practices such as literature discussion and study
, meditation , and writing . Completing the program usually implies competency to guide newcomers which is often encouraged . Sponsees typically do their Fifth
Step , review their moral inventory written as part of the Fourth Step , with their sponsor . The Fifth Step , as well as the Ninth Step , have been compared to
confession and penitence . Michel Foucault , a French philosopher , noted such practices produce intrinsic modifications in the person -- exonerating ,
redeeming and purifying them ; relieves them of their burden of wrong , liberating them and promising salvation . The personal nature of the behavioral issues
that lead to seeking help in twelve - step fellowships results in a strong relationship between sponsee and sponsor . As the relationship is based on spiritual
principles , it is unique and not generally characterized as `` friendship '' .
</item 14>

<item 15>
Twelve-step program
Made a searching and fearless moral inventory of ourselves . Admitted to God , to ourselves , and to another human being the exact nature of our wrongs . Were
entirely ready to have God remove all these defects of character . Humbly asked Him to remove our shortcomings . Made a list of all persons we had harmed , and
became willing to make amends to them all . Made direct amends to such people wherever possible , except when to do so would injure them or others . Continued
to take personal inventory , and when we were wrong , promptly admitted it . Sought through prayer and meditation to improve our conscious contact with God as
we understood Him , praying only for knowledge of His will for us and the power to carry that out . Having had a spiritual awakening as the result of these
steps , we tried to carry this message to alcoholics , and to practice these principles in all our affairs . In some cases , where other twelve - step groups
have adapted the AA steps as guiding principles , step one is uniquely different for each organization , these are sometimes altered to emphasize principles
important to those particular fellowships , or to remove gender - biased language .
</item 15>

<item 16>
Twelve-step program
As AA chapters were increasing in number during the 1930s and 1940s , the guiding principles were gradually defined as the Twelve Traditions . A singleness of
purpose emerged as Tradition Five : `` Each group has but one primary purpose -- to carry its message to the alcoholic who still suffers '' . Consequently ,
drug addicts who do not suffer from the specifics of alcoholism involved in AA hoping for recovery technically are not welcome in `` closed '' meetings unless
they have a desire to stop drinking alcohol . The principles of AA have been used to form many numbers of other fellowships specifically designed for those
recovering from various pathologies ; each emphasizes recovery from the specific malady which brought the sufferer into the fellowship . Twelve steps ( edit )
For more details on this topic , see List of Twelve Step alternate wordings . The following are the original twelve steps as published by Alcoholics Anonymous :
We admitted we were powerless over alcohol -- that our lives had become unmanageable . Came to believe that a Power greater than ourselves could restore us to
sanity . Made a decision to turn our will and our lives over to the care of God as we understood Him .
</item 16>

<item 17>
Twelve-step program
. Alcoholics Anonymous World Services . ISBN 1 - 893007 - 16 - 2 . OCLC 32014950 . Jump up ^ `` World Service Board of Trustees Bulletin # 13 : Some thoughts
regarding our relationship to Alcoholics Anonymous '' . Narcotics Anonymous World Services . February 23 , 2007 . Archived from the original on October 6 , 2007
. Retrieved October 7 , 2007 . Jump up ^ `` NA History Chronology '' . January 13 , 2006 . Archived from the original on March 3 , 2009 . Retrieved October 7 ,
2007 . 1953 : ... this committee met regularly ... From the beginning ... 12 Steps ... 12 Traditions ... All Steps had ' We ' Jump up ^ `` The 12 Steps of
Recovery '' . Archived from the original on 2012 - 11 - 05 . Retrieved August 28 , 2010 . Jump up ^ `` The Twelve Steps of Marijuana Anonymous '' . Retrieved
September 28 , 2012 . Jump up ^ Bill W.
</item 17>

<item 18>
Twelve-step program
. Van Nuys , CA : Narcotics Anonymous World Service Office . ISBN 0 - 912075 - 02 - 3 . OCLC 14377415 . Jump up ^ Crnkovic , A. Elaine ; DelCampo , Robert L. (
March 1998 ) . `` A Systems Approach to the Treatment of Chemical Addiction '' . Contemporary Family Therapy . Springer Science + Business Media . 20 ( 1 ) : 25
-- 36 . doi : 10.1023 / A : 1025084516633 . ISSN 1573 - 3335 . Jump up ^ Hartigan , Francis ( 2001 ) . Bill W. : A Biography of Alcoholics Anonymous Cofounder
Bill Wilson . pp. 161 -- 162 . ISBN 0 - 312 - 28391 - 1 . OCLC 42772358 . Jump up ^ http://www.barefootsworld.net/aatraditions-gv1946.html ^ Jump up to : `` The
Twelve Traditions '' . The A.A. Grapevine . Alcoholics Anonymous .
</item 18>

<item 19>
Twelve-step program
Confidentiality ( edit ) The Twelve Traditions encourage members to practice the spiritual principle of anonymity in the public media and members are also asked
to respect each others ' confidentiality . This is a group norm , however , and not legally mandated ; there are no legal consequences to discourage those
attending twelve - step groups from revealing information disclosed during meetings . Statutes on group therapy do not encompass those associations that lack a
professional therapist or clergyman to whom confidentiality and privilege might apply . Professionals and paraprofessionals who refer patients to these groups ,
to avoid both civil liability and licensure problems , have been advised that they should alert their patients that , at any time , their statements made in
meetings may be disclosed . Cultural identity ( edit ) One review warned of detrimental iatrogenic effects of twelve - step philosophy and labeled the
organizations as cults , while another review asserts that these programs bore little semblance to religious cults and that the techniques used appeared
beneficial to some . Another study found that a twelve - step program 's focus on self - admission of having a problem increases deviant stigma and strips
members of their previous cultural identity , replacing it with the deviant identity .
</item 19>

<item 20>
Twelve-step program
The mental obsession is described as the cognitive processes that causes the individual to repeat the compulsive behavior after some period of abstinence ,
either knowing that the result will be an inability to stop or operating under the delusion that the result will be different . The description in the First
Step of the life of the alcoholic or addict as `` unmanageable '' refers to the lack of choice that the mind of the addict or alcoholic affords concerning
whether to drink or use again . The illness of the spiritual dimension , or `` spiritual malady , '' is considered in all twelve - step groups to be self -
centeredness . The process of working the steps is intended to replace self - centeredness with a growing moral consciousness and a willingness for self -
sacrifice and unselfish constructive action . In twelve - step groups , this is known as a spiritual awakening or religious experience . This should not be
confused with abreaction , which produces dramatic , but ephemeral , changes . In twelve - step fellowships , `` spiritual awakening '' is believed to develop ,
most frequently , slowly over a period of time . In accordance with the First Step , twelve - step groups emphasize self - admission by members of the problem
they are recovering from .
</item 20>
=== END ITEM id=e6aef0b2fa37a758 ===

=== ITEM id=7a5b2b6cac7611ce ===
Gold sentences and facts:
Sentence 0: Brainerd Lakes Regional Airport (IATA: BRD, ICAO: KBRD, FAA LID: BRD) is a public use airport located three nautical miles (6 km) northeast of the central business district of Brainerd, a city in Crow Wing County, Minnesota, United States.
  Fact 0.0: Brainerd Lakes Regional Airport has IATA code BRD.
  Fact 0.1: Brainerd Lakes Regional Airport has ICAO code KBRD.
  Fact 0.2: Brainerd Lakes Regional Airport has FAA LID BRD.
  Fact 0.3: Brainerd Lakes Regional Airport is a public use airport.
  Fact 0.4: Brainerd Lakes Regional Airport is located three nautical miles (6 km) northeast of the central business district of Brainerd.
  Fact 0.5: Brainerd is a city in Crow Wing County, Minnesota, United States.
Sentence 1: Salt Lake City International Airport (IATA: SLC, ICAO: KSLC, FAA LID: SLC) is a civil-military airport located about 4 miles west of Downtown Salt Lake City, Utah in the United States.
  Fact 1.0: Salt Lake City International Airport has IATA code SLC.
  Fact 1.1: Salt Lake City International Airport has ICAO code KSLC.
  Fact 1.2: Salt Lake City International Airport has FAA LID SLC.
  Fact 1.3: Salt Lake City International Airport is a civil-military airport.
  Fact 1.4: Salt Lake City International Airport is located about 4 miles west of Downtown Salt Lake City.
  Fact 1.5: Downtown Salt Lake City is in Utah, United States.

Retrieved items:
<item 1>
Grand Forks Municipal Airport
Grand Forks Municipal Airport is a former airport, located within current city limits approximately 3 mi west-northwest of central Grand Forks, North Dakota.

 It was closed shortly after World War II and is now redeveloped as part of the urban area of Grand Forks.
</item 1>

<item 2>
Jekyll Island Airport
Jekyll Island Airport is a small general aviation airport located in Jekyll Island, GA.

 It is around 2 miles away from central Jekyll Island, GA.

 Due to its small runway size and the nearby Brunswick Golden Isles Airport, no commercial airlines fly there, but scenic tours of the island fly from there.

 The airport has 3 based aircraft, and around 74 aircraft operations a day.
</item 2>

<item 3>
Sharp County Regional Airport
Sharp County Regional Airport (IATA: CKK, ICAO: KCVK, FAA LID: CVK) is a public-use airport in Sharp County, Arkansas, United States.

 It is located three nautical miles (4 mi, 6 km) northeast of the central business district of Ash Flat, Arkansas.

 The airport is owned by the Sharp County Regional Airport Authority.
</item 3>

<item 4>
Green Line (TRAX)
The Green Line is a light rail line on the Utah Transit Authority's (UTA) TRAX system in Salt Lake City, Utah, in the United States, operated by the Utah
Transit Authority (UTA).

 It opened on August 7, 2011, and runs between Airport Station at the Salt Lake City International Airport and West Valley Central Station in West Valley City
(via Downtown Salt Lake City) serving a total of eighteen stations: thirteen in Salt Lake City, one in South Salt Lake, and four in West Valley City.
</item 4>

<item 5>
Salt Lake City Air Route Traffic Control Center
Salt Lake City Air Route Traffic Control Center (ZLC) (radio communications "Salt Lake Center") is one of 22 FAA Area Control Centers in the United States.

 It is located in Salt Lake City, Utah, adjacent to Salt Lake City International Airport.

 It was opened in 1939 and was originally located on the third floor of the old Salt Lake City International Airport terminal.

 The Salt Lake Center (ZLC) covers one of the largest geographical areas of any other control center, totaling approximately 350,000 squares miles.
</item 5>

<item 6>
Atlantic Southeast Airlines Flight 2311
Atlantic Southeast Airlines Flight 2311 was a regularly scheduled commuter flight from Hartsfield–Jackson Atlanta International Airport to Glynco Jetport (since
renamed Brunswick Golden Isles Airport) in Brunswick, Georgia on April 5, 1991.

 The flight, operated using a twin-turboprop Embraer EMB 120 Brasilia, crashed just north of Brunswick while approaching the airport for landing.

 All 23 people aboard the plane were killed, including passengers Sonny Carter and John Tower.

 Four years later, another Embraer Brasilia of ASA crashed in the Georgia countryside in similar circumstances, with nine fatalities.
</item 6>

<item 7>
Pensacola International Airport
Pensacola International Airport (IATA: PNS, ICAO: KPNS, FAA LID: PNS) , formerly Pensacola Gulf Coast Regional Airport and Pensacola Regional Airport (Hagler
Field), is a public use airport three nautical miles (6 km) northeast of the central business district of Pensacola, in Escambia County, Florida, United States.

 It is owned by the City of Pensacola.

 Despite the name, this airport does not offer direct international flights.

 This airport is one of the five major airports in North Florida, others being: Northwest Florida Beaches International Airport, Destin-Fort Walton Beach
Airport Tallahassee International Airport, and Jacksonville International Airport.
</item 7>

<item 8>
Yakutat Airport
Yakutat Airport (IATA: YAK, ICAO: PAYA, FAA LID: YAK) is a state owned, public use airport located three nautical miles (6 km) southeast of the central business
district of Yakutat, a city and borough in the U.S. state of Alaska which has no road access to the outside world.

 Airline service is subsidized by the Essential Air Service program.
</item 8>

<item 9>
Brainerd Lakes Regional Airport
Brainerd Lakes Regional Airport (IATA: BRD, ICAO: KBRD, FAA LID: BRD) is a public use airport located three nautical miles (6 km) northeast of the central
business district of Brainerd, a city in Crow Wing County, Minnesota, United States.

 The airport is owned by the city and county.

 It is mostly used for general aviation but is also served by one commercial airline.
</item 9>

<item 10>
Arena (UTA station)
Arena is a light rail station in Downtown Salt Lake City, Utah, in the United States, served by the Blue Line and Green Line of the Utah Transit Authority's
(UTA) TRAX system.

 The Blue Line has service from the Salt Lake Intermodal Hub in Downtown Salt Lake City to Draper.

 The Green Line has service from the Salt Lake City International Airport and to West Valley City via Downtown Salt Lake City.
</item 10>

<item 11>
900 South (UTA station)
900 South is a light rail station in Downtown Salt Lake City, Utah, in the United States, served by all three lines of Utah Transit Authority's TRAX light rail
system.

 The Blue Line provides service from Downtown Salt Lake City to Draper.

 The Red Line provides service from the University of Utah to the Daybreak Community of South Jordan.

 The Green Line provides service from the Salt Lake City International Airport to West Valley City (via Downtown Salt Lake City).

 The station opened on 19 September 2005 and is operated by the Utah Transit Authority.

 900 South is notable for being the first infill station constructed along an existing line of the TRAX system.
</item 11>

<item 12>
Brunswick Golden Isles Airport
Brunswick Golden Isles Airport (IATA: BQK, ICAO: KBQK, FAA LID: BQK) , previously known as Glynco Jetport, is a county-owned public-use airport located five
nautical miles (9 km) north of the central business district of Brunswick, a city in Glynn County, Georgia, United States.

 It is mostly used for general aviation, but is also served by one commercial airline.
</item 12>

<item 13>
Temple Square (UTA station)
Temple Square is a light rail station in Downtown Salt Lake City, Utah, in the United States, served by the Blue Line and Green Line of the Utah Transit
Authority's (UTA) TRAX system.

 The Blue Line has service from the Salt Lake Intermodal Hub in Downtown Salt Lake City to Draper.

 The Green Line provides service from the Salt Lake City International Airport to West Valley City (via Downtown Salt Lake City).
</item 13>

<item 14>
Salt Lake City International Airport
Salt Lake City International Airport (IATA: SLC, ICAO: KSLC, FAA LID: SLC) is a civil-military airport located about 4 miles west of Downtown Salt Lake City,
Utah in the United States.

 The airport is the closest commercial airport for more than 2.5 million people and is within a 30-minute drive of nearly 1.3 million jobs.
</item 14>

<item 15>
San Antonio International Airport
San Antonio International Airport (IATA: SAT, ICAO: KSAT, FAA LID: SAT) is an international airport located in San Antonio, Texas and serving the Greater San
Antonio metropolitan area.

 It is located in Uptown Central San Antonio, about 8 miles north of Downtown.

 Its has three runways and covers 2,305 acres (933 ha).

 Its elevation is 809 ft above sea level.

 SAT is a Class C airport.
</item 15>

<item 16>
Dane County Regional Airport
Dane County Regional Airport (DCRA) (IATA: MSN, ICAO: KMSN, FAA LID: MSN) (Truax Field) is a civil-military airport located six miles northeast of downtown
Madison, the capital of Wisconsin.

 In the Federal Aviation Administration (FAA) National Plan of Integrated Airport Systems for 2017–2021, it is categorized as a small-hub primary commercial
service facility.
</item 16>

<item 17>
City Center (UTA station)
City Center is a light rail station in Downtown Salt Lake City, Utah, in the United States, served by the Blue Line and Green Line of the Utah Transit
Authority's (UTA) TRAX system.

 The Blue Line has service from the Salt Lake Intermodal Hub in Downtown Salt Lake City to Draper.

 The Green Line provides service from the Salt Lake City International Airport to West Valley City (via Downtown Salt Lake City).
</item 17>

<item 18>
North Temple Bridge/Guadalupe (UTA station)
North Temple Bridge/Guadalupe is a light rail and commuter rail station in Salt Lake City, Utah, United States served by the Green Line of Utah Transit
Authority's (UTA) TRAX light rail system and by the "FrontRunner", UTA's commuter rail train that operates along the Wasatch Front with service from Pleasant
View in northern Weber County through Ogden, Davis County, Salt Lake City, and Salt Lake County to Provo in central Utah County.

 The Green Line provides service from the Salt Lake City International Airport to West Valley City (via Downtown Salt Lake City) and connects with the rest of
the TRAX system and UTA's S Line streetcar.

 Although the official name of the station is "North Temple Bridge/Guadalupe", it often referenced by UTA as simply North Temple.
</item 18>

<item 19>
WLMR
WLMR (1450 AM) is a radio station broadcasting a religious format.

 Licensed to Chattanooga, Tennessee, USA, the station serves the Chattanooga area.

 The station is currently owned by Wilkins Communications Network, Inc. and features programming from USA Radio Network.

 In the early 1980s, the station was automated and played country music from studios in a strip mall on Brainerd Rd.

 It was also Chattanooga's first talk radio station when it held the WZRA call letters.

 WZRA was the first home of Jeff Styles, and also featured well known personalities such as Kelly McCoy and Robert T. Nash.
</item 19>

<item 20>
Courthouse (UTA station)
Courthouse is a light rail station in Downtown Salt Lake City, Utah, United States serviced by all three lines of Utah Transit Authority's TRAX light rail
system.

 The Blue Line provides service from Downtown Salt Lake City to Draper.

 The Red Line provides service from the University of Utah to the Daybreak Community of South Jordan.

 The Green Line provides service from the Salt Lake City International Airport to West Valley City (via Downtown Salt Lake City).
</item 20>
=== END ITEM id=7a5b2b6cac7611ce ===

=== ITEM id=943285e372ffd7af ===
Gold sentences and facts:
Sentence 0: Cassiope is a genus of 9-12 small shrubby species in the family Ericaceae.
  Fact 0.0: Cassiope is a genus of 9 to 12 small shrubby species.
  Fact 0.1: Cassiope is in the family Ericaceae.
Sentence 1: Deutzia ( or ) is a genus of about 60 species of flowering plants in the family Hydrangeaceae, native to eastern and central Asia (from the Himalayas east to Japan and the Philippines), and Central America and also Europe.
  Fact 1.0: Deutzia is a genus of about 60 species of flowering plants.
  Fact 1.1: Deutzia is in the family Hydrangeaceae.
  Fact 1.2: Deutzia is native to eastern Asia.
  Fact 1.3: Deutzia is native to central Asia.
  Fact 1.4: Deutzia is native from the Himalayas east to Japan and the Philippines.
  Fact 1.5: Deutzia is native to Central America.
  Fact 1.6: Deutzia is also native to Europe.

Retrieved items:
<item 1>
Psychopsis
Psychopsis, abbreviated Psychp in horticultural trade, is a genus of 5 known species of orchids native to northern South America, Central America and Trinidad.

 It was formerly included in the massively paraphyletic "wastebin genus" "Oncidium".

 The genus as a whole is commonly called butterfly orchids, but some species of other orchid genera are also called thus.
</item 1>

<item 2>
Cassytha
Cassytha is a genus of some two dozen species of obligately parasitic vines in the family Lauraceae.

 Superficially, and in some aspects of their ecology, they closely resemble plants in the unrelated genus "Cuscuta", the dodders.

 When fruit and flowers are absent in the field, the physical resemblance is so close that few people without technical training can tell them apart.

 In this respect and in their ecology the two genera present a spectacular example of convergent evolution.

 In its divergence from habits typical of the Lauraceae, "Cassytha" also presents examples of mosaic evolution
</item 2>

<item 3>
Dieffenbachia
Dieffenbachia is a genus of tropical flowering plants in the family Araceae.

 It is native to the New World Tropics from Mexico and the West Indies south to Argentina.

 Some species are widely cultivated as ornamental plants, especially as houseplants, and have become naturalized on a few tropical islands.
</item 3>

<item 4>
Lithocarpus
Lithocarpus is a genus in the beech family Fagaceae, differing from "Quercus" in the erect spikes of insect-pollinated male flowers and the short styles with
punctate stigmas on the female flowers.

 The World Checklist (see link below) accepts 334 species, though some other texts suggest as few as 100 species.

 About 100 Asian species of the genus were formerly treated in the genus "Pasania".

 All are native to east and southeast Asia.

 These Asian species do not have a well-known English vernacular name, though the generic term stone oak has been proposed.
</item 4>

<item 5>
Deutzia
Deutzia ( or ) is a genus of about 60 species of flowering plants in the family Hydrangeaceae, native to eastern and central Asia (from the Himalayas east to
Japan and the Philippines), and Central America and also Europe.

 By far the highest species diversity is in China, where 50 species occur.
</item 5>

<item 6>
Aubrieta
Aubrieta (commonly known as Aubretia) is a genus of about 12 species of flowering plants in the cabbage family Brassicaceae.

 The genus is named after Claude Aubriet, a French flower-painter.

 It originates from southern Europe east to central Asia but is now a common garden escape throughout Europe.

 It is a low, spreading plant, hardy, evergreen and perennial, with small violet, pink or white flowers, and inhabits rocks and banks.

 It prefers light, well-drained soil, is tolerant of a wide pH range, and can grow in partial shade or full sun.
</item 6>

<item 7>
Cassiope mertensiana
Cassiope mertensiana is a species of flowering plant known by the common names western moss heather and white mountain heather.
</item 7>

<item 8>
Dictyosperma
Dictyosperma is a monotypic genus of flowering plant in the palm family found in the Mascarene Islands in the Indian Ocean (Mauritius, Réunion and Rodrigues).

 The sole species, Dictyosperma album, is widely cultivated in the tropics but has been farmed to near extinction in its native habitat.

 It is commonly called princess palm or hurricane palm, the latter owing to its ability to withstand strong winds by easily shedding leaves.

 It is closely related to, and resembles, palms in the "Archontophoenix" genus.

 The genus is named from two Greek words meaning "net" and "seed" and the epithet is Latin for "white", the common color of the crownshaft at the top of the
trunk.
</item 8>

<item 9>
The entries describe diverse plants and one crab genus. Mascarene Dictyosperma album, the wind-shedding “hurricane palm,” is widely cultivated but nearly
extinct in its native range. Canary Islands Adenocarpus viscosus grows above 1,800 m. Dregea vines occur in Africa and southern Asia; Duranta shrubs and trees
are ornamental, with D. erecta invasive in several regions. Tropical Dieffenbachia are popular houseplants
</item 9>

<item 10>
Aizoaceae
Aizoaceae (the fig-marigold family) is a large family of dicotyledonous flowering plants containing 135 genera and about 1900 species.

 They are commonly known as stone plants or carpet weeds.

 They are often called vygies in South Africa and New Zealand.

 Species that resemble stones or pebbles are sometimes called mesembs.

 Several species are known as ice plants because of the glistening globular bladder cells covering their stems, fruit and leaves, "... they sparkle like ice
crystals."
</item 10>

<item 11>
Echeveria
Echeveria is a large genus of flowering plants in the Crassulaceae family, native to semi-desert areas of Central America, Mexico and northwestern South
America.
</item 11>

<item 12>
Lepidozamia comprises two Australian rainforest cycads (2n=18). Orange Field, a Sri Lankan tea factory founded in 1950, makes about 500,000 kg of black tea
annually for Middle Eastern and CIS markets, sourcing from 750 smallholders. Lithocarpus has 334 accepted East/Southeast Asian species; three Java endemics
listed here are endangered, while L. glaber occurs in Japan, China and Taiwan. Oaks (Querc
</item 12>

<item 13>
Yucca
Yucca is a genus of perennial shrubs and trees in the family Asparagaceae, subfamily Agavoideae.

 Its 40-50 species are notable for their rosettes of evergreen, tough, sword-shaped leaves and large terminal panicles of white or whitish flowers.

 They are native to the hot and dry (arid) parts of the Americas and the Caribbean.

 Early reports of the species were confused with the cassava ("Manihot esculenta").

 Consequently, Linnaeus mistakenly derived the generic name from the Taíno word for the latter, "yuca" (spelled with a single "c").

 It is commonly found growing in rural graveyards and when in bloom the cluster of (usually pale) flowers on a thin stalk appear as floating apparitions.
</item 13>

<item 14>
Eucryphia: seven mostly evergreen South American/Australian trees; classified in Cunoniaceae. Bothriochloa ischaemum: widespread grass; var. songarica invasive
in Texas. Eriogonum buckwheats: genus diverse across North America; E. heracleoides inhabits western U.S.; E. diclinum forms low mats on serpentine soils; E.
crosbyae occurs in Oregon/Nevada.
</item 14>

<item 15>
Cassiope lycopodioides
Cassiope lycopodioides, Haida Gwaii mountain-heather or clubmoss mountain heather, is a plant species native to southern Alaska, British Columbia, and the US
State of Washington.

 It is found on rocky slopes in arctic and alpine tundra at elevations up to 2000 m.

 In Washington, it is reported only from King County.

 The specific epithet ""lycopodioides"" refers to the plant's superficial resemblance to some species of clubmoss "(Lycopodium" sensu lato).
</item 15>

<item 16>
Deutzia silvestrii
Deutzia silvestrii is a plant species in the family Hydrangeaceae.
</item 16>

<item 17>
Cassiope
Cassiope is a genus of 9-12 small shrubby species in the family Ericaceae.

 They are native to the Arctic and north temperate montane regions.

 The genus is named after Cassiopeia of Greek mythology.

 Common names, shared with several other similar related genera, include heather and heath.

 They have scale-like leaves lying against the stems, and produce solitary bell-shaped flowers in late spring.

 Though hardy, flowers can be damaged by late frosts.
</item 17>

<item 18>
Deckenia (crab)
Deckenia is a genus of freshwater crabs from East Africa, in the family Potamonautidae, or sometimes in a family of its own, Deckeniidae.

 The genus was named by Hilgendorf after Karl Klaus von der Decken who collected the first examples during his expeditions to Africa.

 Both species live in swamps from Eyl in Somalia to Dar es Salaam, Tanzania, both in coastal areas and further inland.

 A third species, "Deckenia alluaudi", lives in the Seychelles, and has been transferred to a separate genus, "Seychellum".
</item 18>

<item 19>
Deutzia ningpoensis
Deutzia ningpoensis is a shrub in the family Hydrangeaceae.

 The species is endemic to China.

 It grows to between 1 and 2.5 metres high and produces panicles of white flowers from May to July in its native range.
</item 19>

<item 20>
Lepidozamia
Lepidozamia is a genus of two species of cycad, both endemic to Australia.

 The name, derived from the Greek word lepidos, meaning scaly, refers to the scale-like structure of the stem and leaf bases.

 They are native to rainforest climates in eastern Queensland and eastern New South Wales.

 They have a chromosome number of 2n = 18.
</item 20>
=== END ITEM id=943285e372ffd7af ===
