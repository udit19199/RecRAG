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

=== ITEM id=136401815602423c ===
Gold sentences and facts:
Sentence 0: Islami Somaz Bank Limited Al - Arafah Islami Bank Limited EXIM Bank Limited First Security Islami Bank Limited ICB Islamic Bank Limited Islami Bank Bangladesh Limited Shahjalal Islami Bank Limited Social Islami Bank Limited Union Bank Limited
  Fact 0.0: Islami Somaz Bank Limited is listed as a bank.
  Fact 0.1: Al - Arafah Islami Bank Limited is listed as a bank.
  Fact 0.2: EXIM Bank Limited is listed as a bank.
  Fact 0.3: First Security Islami Bank Limited is listed as a bank.
  Fact 0.4: ICB Islamic Bank Limited is listed as a bank.
  Fact 0.5: Islami Bank Bangladesh Limited is listed as a bank.
  Fact 0.6: Shahjalal Islami Bank Limited is listed as a bank.
  Fact 0.7: Social Islami Bank Limited is listed as a bank.
  Fact 0.8: Union Bank Limited is listed as a bank.

Retrieved items:
<item 1>
Economy of India
The total bank deposits increased from ₹ 59.1 billion ( US $910 million ) in 1970 -- 71 to ₹ 38,309.22 billion ( US $590 billion ) in 2008 -- 09 . Despite an
increase of rural branches -- from 1,860 or 22 % of the total in 1969 to 30,590 or 42 % in 2007 -- only 32,270 of 500,000 villages are served by a scheduled
bank . India 's gross domestic savings in 2006 -- 07 as a percentage of GDP stood at a high 32.8 % . More than half of personal savings are invested in physical
assets such as land , houses , cattle , and gold . The government - owned public - sector banks hold over 75 % of total assets of the banking industry , with
the private and foreign banks holding 18.2 % and 6.5 % respectively . Since liberalisation , the government has approved significant banking reforms .
</item 1>

<item 2>
List of banks in Bangladesh
National Finance Limited National Housing Finance and Investments Limited People 's Leasing and Financial Services Limited Phoenix Finance and Investments
Limited Premier Leasing & Finance Limited Prime Finance & Investment Limited Reliance Finance Limited Saudi - Bangladesh Industrial & Agricultural Investment
Company Limited SEAF Bangladesh Venture Limited The UAE - Bangladesh Investment Company Limited Union Capital Limited United Finance Limited Uttara Finance and
Investments Limited Specialized Financial Institutions ( Semi Formal Sector ) ( edit ) House Building Financial Corporation ( HBFC ) Palli Karma Sahayak
Foundation ( PKSF ) References ( edit ) ^ Jump up to : `` Financial System '' . Central Bank of Bangladesh . Retrieved 9 August 2016 . Jump up ^ `` Relevant
links '' . Central Bank of Bangladesh . Retrieved 7 February 2018 .
</item 2>

<item 3>
List of banks in Bangladesh
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 3>

<item 4>
Toyota
2000s ( edit ) In 2001 , Toyota 's Toyo Trust and Banking merged with two other banks to form UFJ Bank , which was accused of corruption by Japan 's government
for making bad loans to alleged Yakuza crime syndicates with executives accused of blocking Financial Service Agency inspections . The UFJ was listed among
Fortune Magazine 's largest money - losing corporations in the world , with Toyota 's chairman serving as a director . At the time , the UFJ was one of the
largest shareholders of Toyota . As a result of Japan 's banking crisis , UFJ merged with the Bank of Tokyo - Mitsubishi to become the Mitsubishi UFJ Financial
Group . In 2002 , Toyota managed to enter a Formula One works team and establish joint ventures with French motoring companies Citroën and Peugeot a year after
Toyota started producing cars in France . Toyota ranked eighth on Forbes 2000 list of the world 's leading companies for the year 2005 but slid to 55 for 2011 .
The company was number one in global automobile sales for the first quarter of 2008 .
</item 4>

<item 5>
List of banks in Bangladesh
Rupali Bank Ltd . Bangladesh Krishi Bank Bangladesh Development Bank Limited . Basic Bank Limited Private Commercial Banks ( edit ) AB Bank Limited Bangladesh
Commerce Bank Limited Bank Asia Limited Bengal Bank Limited BRAC Bank Limited City Bank Limited Dhaka Bank Limited Dutch - Bangla Bank Limited Eastern Bank
Limited IFIC Bank Limited Jamuna Bank Limited Meghna Bank Limited Mercantile Bank Limited Midland Bank Modhumoti Bank Limited Mutual Trust Bank Limited National
Bank Limited National Credit & Commerce Bank Limited NRB Bank Limited NRB Commercial Bank Limited One Bank Limited Premier Bank Limited Prime Bank Limited
Pubali Bank Limited South Bangla Agriculture & Commerce Bank Limited Southeast Bank Limited Standard Bank Limited The Farmers Bank Limited Trust Bank Limited
United Commercial Bank Limited Uttara Bank Limited Shimanto Bank Ltd Islamic Commercial Private Banks ( edit ) Islami Somaz Bank Limited Al - Arafah Islami Bank
Limited EXIM Bank Limited First Security Islami Bank Limited ICB Islamic Bank Limited Islami Bank Bangladesh Limited Shahjalal Islami Bank Limited Social Islami
Bank Limited Union Bank Limited Foreign Commercial Banks ( edit ) Bank Al - Falah Limited Citibank N.
</item 5>

<item 6>
Economy of India
The Indian money market is classified into the organised sector , comprising private , public and foreign - owned commercial banks and cooperative banks ,
together known as ' scheduled banks ' ; and the unorganised sector , which includes individual or family - owned indigenous bankers or money lenders and
non-banking financial companies . The unorganised sector and microcredit are preferred over traditional banks in rural and sub-urban areas , especially for
non-productive purposes such as short - term loans for ceremonies . Prime Minister Indira Gandhi nationalised 14 banks in 1969 , followed by six others in 1980
, and made it mandatory for banks to provide 40 % of their net credit to priority sectors including agriculture , small - scale industry , retail trade and
small business , to ensure that the banks fulfilled their social and developmental goals . Since then , the number of bank branches has increased from 8,260 in
1969 to 72,170 in 2007 and the population covered by a branch decreased from 63,800 to 15,000 during the same period .
</item 6>

<item 7>
List of banks in Bangladesh
Central Bank of Bangladesh . Retrieved 7 February 2018 . ( hide ) List of banks in Asia Sovereign states Afghanistan Armenia Azerbaijan Bahrain Bangladesh
Bhutan Brunei Cambodia China Cyprus East Timor ( Timor - Leste ) Egypt Georgia India Indonesia Iran Iraq Israel Japan Jordan Kazakhstan North Korea South Korea
Kuwait Kyrgyzstan Laos Lebanon Malaysia Maldives Mongolia Myanmar Nepal Oman Pakistan Philippines Qatar Russia Saudi Arabia Singapore Sri Lanka Syria Tajikistan
Thailand Turkey Turkmenistan United Arab Emirates Uzbekistan Vietnam Yemen States with limited recognition Abkhazia Artsakh Northern Cyprus Palestine South
Ossetia Taiwan Dependencies and other territories British Indian Ocean Territory Christmas Island Cocos ( Keeling ) Islands Hong Kong Macau Retrieved from ``
https://en.wikipedia.org/w/index.php?title=List_of_banks_in_Bangladesh&oldid=832850714 '' Categories : Lists of companies of Bangladesh Lists of banks by
country Banks of Bangladesh Lists of banks Talk Contents About Wikipedia বাংলা Edit links This page was last edited on 28 March 2018 , at 10 : 02 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 7>

<item 8>
Agriculture in India
Reserve Bank of India Governors India Government Mint Financial services Banking Banks Insurance Bombay Stock Exchange National Stock Exchange Multi Commodity
Exchange Bullion Black money Stock exchanges History Economic development Economic liberalisation Licence Raj Green revolution Government initiatives Numbering
system People Billionaires Businesspeople Demography Income Poverty Labour law Pensions EPFO NPS PPF States Andhra Pradesh Assam Bihar Delhi Goa Gujarat Haryana
Himachal Pradesh Jammu and Kashmir Karnataka Kerala Madhya Pradesh Maharashtra Mizoram Odisha Punjab Rajasthan Tamil Nadu Telangana Uttarakhand Uttar Pradesh
West Bengal Sectors Agriculture Livestock Fishing Automotive Defence Construction Education Energy Nuclear Solar Wind Entertainment Forestry Gambling Healthcare
Information technology Media Cinema Television Printing Mining Coal Iron and Steel Pharmaceuticals Retail Science and technology Biotechnology
Telecommunications Textiles Tourism Transport Aviation Civil Ports Rail Utilities Electricity Water Commons Wikiquotes Agriculture in Asia Sovereign states
Afghanistan Armenia Azerbaijan Bahrain Bangladesh Bhutan Brunei Cambodia China Cyprus East Timor ( Timor - Leste ) Egypt Georgia India Indonesia Iran Iraq
Israel Japan Jordan Kazakhstan North Korea South Korea Kuwait Kyrgyzstan Laos Lebanon Malaysia Maldives Mongolia Myanmar Nepal Oman Pakistan Philippines Qatar
Russia Saudi Arabia Singapore Sri Lanka Syria Tajikistan Thailand Turkey Turkmenistan United Arab Emirates Uzbekistan Vietnam Yemen States with limited
recognition Abkhazia
</item 8>

<item 9>
List of banks in Bangladesh
List of banks in Bangladesh - wikipedia List of banks in Bangladesh Jump to : navigation , search The banking sector in Bangladesh consists of several types of
institution : Contents ( hide ) 1 Central bank 2 Scheduled Banks 3 State Owned Banks 4 Private Commercial Banks 5 Islamic Commercial Private Banks 6 Foreign
Commercial Banks 7 Non-Scheduled Banks 8 Non Bank Financial Institutions 9 Specialized Financial Institutions ( Semi Formal Sector ) 10 References Central Bank
( edit ) Bangladesh Bank is the central bank of Bangladesh and the chief regulatory authority in the banking sector . Pursuant to Bangladesh Bank Order , 1972
the Government of Bangladesh reorganized the Dhaka Branch of the State Bank of Pakistan as the central bank of the country , and named it Bangladesh Bank with
retrospective effect from 16 December 1971 . Scheduled banks ( edit ) Secheduled Banks are licensed under the Bank Company Act , 1991 ( Amended up to 2013 ) .
State Owned Banks ( edit ) Sonali Bank Ltd . Janata Bank Ltd . Agrani Bank Ltd . Rupali Bank Ltd . Bangladesh Krishi Bank Bangladesh Development Bank Limited .
</item 9>

<item 10>
List of banks in Bangladesh
A Commercial Bank of Ceylon PLC Habib Bank Limited National Bank of Pakistan Standard Chartered Bank State Bank of India Punjab National Bank Woori Bank HSBC
Non-scheduled banks ( edit ) Non-Scheduled Banks are licensed only for specific functions and objectives , and do not offer the same range of services as
scheduled banks . Ansar VDP Unnayan Bank Karmashangosthan Bank Probashi Kollyan Bank Grameen Bank Jubilee Bank Palli Sanchay Bank Non Bank Financial
Institutions ( edit ) Investment Corporation of Bangladesh Agrani SME Financing Company Limited Bangladesh Finance and Investment Company Limited Bangladesh
Industrial Finance Company Limited Bangladesh Infrastructure Finance Fund Limited Bay Leasing and Investment Limited CAPM Venture Capital and Finance Limited
Delta Brac Housing Finance Corporation Limited Far - east Finance & Investment Limited FAS Finance & Investment Limited First Finance Limited GSP Finance
Company ( Bangladesh ) Limited Hajj Finance Company Limited IDLC Finance Limited Industrial and Infrastructure Development Finance Company Limited IPDC Finance
Limited Infrastructure Development Company Limited International Leasing and Financial Services Limited Islamic Finance and Investment Limited LankaBangla
Finance Limited Meridian Finance and Investment Limited MIDAS Financing Limited National Finance Limited National Housing Finance and Investments Limited People
's Leasing and Financial Services Limited Phoenix Finance
</item 10>
=== END ITEM id=136401815602423c ===

=== ITEM id=ccca6bf484dc6d42 ===
Gold sentences and facts:
Sentence 0: `` The Glory of Love '' is a song written by Billy Hill , recorded by Benny Goodman in 1936 , whose version was a number one pop hit . In 1951 , R&B vocal group , The Five Keys , had their biggest R&B hit with their version of the song , hitting number one on the R&B chart for four non-consecutive weeks . Although The Five Keys recording sold a reported million copies pressed recordings are very rare .
  Fact 0.0: The Glory of Love is a song.
  Fact 0.1: The Glory of Love was written by Billy Hill.
  Fact 0.2: The Glory of Love was recorded by Benny Goodman in 1936.
  Fact 0.3: Benny Goodman's version of The Glory of Love was a number one pop hit.
  Fact 0.4: In 1951, the R&B vocal group The Five Keys had their biggest R&B hit with their version of The Glory of Love.
  Fact 0.5: The Five Keys' version hit number one on the R&B chart for four non-consecutive weeks.
  Fact 0.6: The Five Keys' recording reportedly sold a million copies.
  Fact 0.7: Pressed recordings of The Five Keys' version are very rare.
Sentence 1: `` The Glory of Love '' Single by Benny Goodman Released 1936 Format 78 rpm vinyl Recorded 1936 Genre Pop Songwriter ( s ) Billy Hill Benny Goodman singles chronology `` The Glory of Love ' '' ( 1936 ) The Glory of Love'1936 The Five Keys singles chronology `` The Glory of Love ' '' ( 1951 ) The Glory of Love'1951 `` Yes Sir , That 's My Baby '' ( 1952 ) Yes Sir , That 's My Baby1952
  Fact 1.0: The Glory of Love is a single by Benny Goodman.
  Fact 1.1: The Glory of Love was released in 1936.
  Fact 1.2: The Glory of Love has the format 78 rpm vinyl.
  Fact 1.3: The Glory of Love was recorded in 1936.
  Fact 1.4: The Glory of Love has the genre pop.
  Fact 1.5: The songwriter of The Glory of Love is Billy Hill.
  Fact 1.6: The Benny Goodman singles chronology lists The Glory of Love (1936).
  Fact 1.7: The Five Keys singles chronology lists The Glory of Love (1951).
  Fact 1.8: The Five Keys singles chronology lists Yes Sir, That's My Baby (1952).

Retrieved items:
<item 1>
Let My Love Open the Door
Psychoderelict O Parvardigar Related articles Songs Songs Written Albums Peter Meaden The Who Deep End Tommy ( film ) The Who 's Tommy Tommy ( EP ) Tommy (
soundtrack ) The Boy Who Heard Music Quadrophenia ( musical ) Quadrophenia ( film ) Quadrophenia ( soundtrack ) The Lifehouse Method Horse 's Neck Who I Am Eel
Pie Publishing Eel Pie Studios Double O Cliff Townshend Emma Townshend Simon Townshend The Wick Ashdown House , Oxfordshire The Boathouse , Twickenham Chapel
House , Twickenham Retrieved from `` https://en.wikipedia.org/w/index.php?title=Let_My_Love_Open_the_Door&oldid=838422442 '' Categories : 1980 singles Debut
singles Pete Townshend songs Songs written by Pete Townshend 1980 songs Atco Records singles Song recordings produced by Pete Townshend British new wave songs
Hidden categories : Webarchive template wayback links Music infoboxes with deprecated parameters Articles with hAudio microformats Talk Contents About Wikipedia
Čeština Español Euskara Edit links This page was last edited on 26 April 2018 ,
</item 1>

<item 2>
Let My Love Open the Door
Imdb.com. 2017 - 05 - 12 . Retrieved 2018 - 03 - 30 . External links ( edit ) Lyrics of this song at MetroLyrics ( hide ) Pete Townshend Discography Studio
albums Who Came First Rough Mix ( w / Ronnie Lane ) Empty Glass All the Best Cowboys Have Chinese Eyes White City : A Novel The Iron Man : A Musical
Psychoderelict Classic Quadrophenia Meher Baba tribute albums ( w / Ronnie Lane et al . ) Happy Birthday I Am With Love O ' Parvardigar Live albums Deep End
Live !
</item 2>

<item 3>
You'll Never Find Another Love Like Mine
Record Research . p. 213 . Jump up ^ `` Billboard Hot 100 '' . 1976 - 09 - 04 . Retrieved 2015 - 06 - 07 . Jump up ^ `` Billboard Hot 100 '' . 1976 - 09 - 11 .
Retrieved 2015 - 06 - 07 . Jump up ^ `` The Hits Just Keep On Comin ' : You 'll Never Find Another Love Like Mine '' . Hitsjustkeeponcomin.blogspot.com. 2005 -
01 - 12 . Retrieved 2016 - 10 - 12 . Jump up ^ ( 1 ) Jump up ^ `` Archived copy '' . Archived from the original on June 2 , 2016 . Retrieved October 27 , 2015 .
Jump up ^ `` Image : RPM Weekly - Library and Archives Canada '' . Bac-lac.gc.ca . Retrieved 2016 - 10 - 12 . Jump up ^ Whitburn , Joel ( 2002 ) . Top Adult
Contemporary : 1961 - 2001 . Record Research .
</item 3>

<item 4>
Joy to the World (Three Dog Night song)
Sugar '' -- The Archies 1970 : `` Bridge over Troubled Water '' -- Simon & Garfunkel 1971 : `` Joy to the World '' -- Three Dog Night 1972 : `` The First Time
Ever I Saw Your Face '' -- Roberta Flack 1973 : `` Tie a Yellow Ribbon Round the Ole Oak Tree '' -- Tony Orlando and Dawn 1974 : `` The Way We Were '' -- Barbra
Streisand 1975 : `` Love Will Keep Us Together '' -- Captain & Tennille 1976 : `` Silly Love Songs '' -- Wings 1977 : `` Tonight 's the Night ( Gonna Be Alright
) '' -- Rod Stewart 1978 : `` Shadow Dancing '' -- Andy Gibb 1979 : `` My Sharona '' -- The Knack Complete list ( 1946 -- 1959 ) ( 1960 -- 1979 ) ( 1980 -- 1999
) ( 2000 -- 2019 ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 4>

<item 5>
Let My Love Open the Door
It reached number five in Canada . Contents ( hide ) 1 Background 2 Chart performance 2.1 Weekly charts 2.2 Year - end charts 3 Personnel 4 Covers 5 List of
Films , TV Shows , and Other Media featuring the track 6 References 7 External links Background ( edit ) Although Townshend is a devotee to the religious guru
Meher Baba , he claimed in the liner notes of his Anthology CD that `` Jesus sings '' on the track . `` Let My Love Open the Door '' was released as the second
single from Empty Glass in Britain , where it was backed with the non-album tracks `` Classified '' and `` Greyhound Girl . '' The song was a minor British hit
, reaching # 46 . The song saw more success when it was released as the debut single from Empty Glass in America , where the song reached # 9 . It was Pete
Townshend 's only solo top 10 hit on the Billboard Hot 100 , but The Who 's song `` I Can See For Miles , '' which was written by Townshend , reached the same
position on the chart 13 years earlier .
</item 5>

<item 6>
The Glory of Love (song)
The Glory of Love ( song ) - wikipedia The Glory of Love ( song ) Jump to : navigation , search This article needs additional citations for verification .
Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( December 2015 ) ( Learn how and
when to remove this template message ) For the song by Peter Cetera , see Glory of Love . `` The Glory of Love '' Single by Benny Goodman Released 1936 Format
78 rpm vinyl Recorded 1936 Genre Pop Songwriter ( s ) Billy Hill Benny Goodman singles chronology `` The Glory of Love ' '' ( 1936 ) The Glory of Love'1936 The
Five Keys singles chronology `` The Glory of Love ' '' ( 1951 ) The Glory of Love'1951 `` Yes Sir , That 's My Baby '' ( 1952 ) Yes Sir , That 's My Baby1952 ``
The Glory of Love '' is a song written by Billy Hill , recorded by Benny Goodman in 1936 , whose version was a number one pop hit .
</item 6>

<item 7>
Let My Love Open the Door
at 22 : 30 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 7>

<item 8>
Let My Love Open the Door
Initially , Townshend 's manager despised the track due to it `` not sounding like Townshend , '' and wanted it to be removed from Empty Glass . However , upon
the song 's chart success , his manager called to apologize . Despite the song 's critical and commercial success , Pete Townshend did not consider it one of
his best songs . He told Rolling Stone in an interview that `` Let My Love Open the Door '' was `` just a ditty , '' also claiming that he preferred his minor
US hit `` A Little Is Enough '' from the same album . In 1996 , Townshend released a new version of the song , called `` the E. Cola mix '' , turning the song
into a ballad . This version appeared in different television shows and film soundtracks . Chart performance ( edit ) Weekly charts ( edit ) Chart ( 1980 ) Peak
position Canada RPM 100 5 UK Singles Chart 46 U.S. Billboard Hot 100 9 U.S. Cash Box Top 100 11 Year - end charts ( edit ) Chart ( 1980 ) Rank Canada 35 U.S.
</item 8>

<item 9>
The Day the Music Died
ISBN 978 - 0 - 89672 - 365 - 8 . Crouse , Richard ( 2012 ) . Who Wrote The Book of Love ? . Random House Digital . ISBN 978 - 0 - 385 - 67442 - 3 . Everitt ,
Rich ( 2004 ) . Falling Stars : Air Crashes That Filled Rock and Roll Heaven . Harbor House . ISBN 978 - 1 - 891799 - 04 - 4 . McDonald , Les ( 2010 ) . The Day
the Music Died . Xlibris Corporation . ISBN 978 - 1 - 4691 - 1356 - 2 . Jennings , Waylon ; Kaye , Lenny ( 1996 ) . Waylon : An Autobiography . Warner Books .
ISBN 978 - 0 - 446 - 51865 - 9 . Schuck , Raymond ( 2012 ) . Do You Believe in Rock and Roll ? Essays on Don Mclean 's American Pie . McFarland .
</item 9>

<item 10>
Let My Love Open the Door
Billboard Hot 100 59 U.S. Cashbox 92 Personnel ( edit ) Pete Townshend : vocals , guitars , synths John `` Rabbit '' Bundrick : `` straight '' keyboards Simon
Phillips : drums Tony Butler : bass guitar Ted Jensen - mastering engineer Covers ( edit ) A version of this song by Luminate appears on The Covers EP . It was
also covered by M. Ward ( for the 2005 Starbucks compilation album , Sweetheart 2005 : Love Songs ) Christian rock group Audio Adrenaline covered this song on
their 1999 album Underdog . Natalie Imbruglia covered the song on her album Male released in 2015 . Great Big Sea covered the song on their 2012 album XX .
Roger Daltrey covered the song in 2015 for a campaign involving Teen Cancer America and First Citizens Bank . A full version was released in February 2016 ,
with all proceeds going to Teen Cancer America . The group Rogue Wave also covered it in `` Cover me '' released in 2017 .
</item 10>

<item 11>
The Glory of Love (song)
Although The Five Keys recording sold a reported million copies pressed recordings are very rare . Contents ( hide ) 1 Charts 1.1 Weekly charts 2 Otis Redding
version 3 Charts 3.1 Weekly charts 4 References Charts ( edit ) Weekly charts ( edit ) Chart ( 1951 ) Peak position US Billboard Hot Rhythm & Blues Songs Otis
Redding version ( edit ) `` The Glory of Love '' Single by Otis Redding from the album The Dock of the Bay B - side `` I 'm Coming Home '' Released 1967 Format
7 '' vinyl Recorded December , 1967 Genre Soul , Pop Length 2 : 38 Label Volt S419 Songwriter ( s ) Billy Hill Producer ( s ) Steve Cropper Otis Redding singles
chronology `` Shake '' ( 1967 ) `` The Glory of Love '' ( 1967 ) `` Tramp '' ( 1967 ) `` Shake '' ( 1967 ) `` The Glory of Love '' ( 1967 ) `` Tramp '' ( 1967 )
In 1967 , Otis Redding recorded a cover version for his 1968 album , The Dock of the Bay .
</item 11>

<item 12>
God Save the Queen
78 ( 1842 ) . Gaetano Donizetti used this anthem in his opera `` Roberto Devereux '' . Joachim Raff used this anthem in his Jubelouverture , Opus 103 ( 1864 )
dedicated to Adolf , Herzog von Nassau , on the 25th anniversary of his reign . Gioachino Rossini used this anthem in the last scene of his `` Il viaggio a
Reims '' , when all the characters , coming from many different European countries , sing a song which recalls their own homeland . Lord Sidney , bass , sings
`` Della real pianta '' on the notes of `` God Save the King '' . Samuel Ramey used to interpolate a spectacular virtuoso cadenza at the end of the song .
Fernando Sor used the anthem in his 12 Studies , Op. 6 : No. 10 in C Major in the section marked ' Maestoso . ' Arthur Sullivan quotes the anthem at the end of
his ballet Victoria and Merrie England .
</item 12>

<item 13>
God Save the Queen
Some of these are : The French Marquise de Créquy wrote in her Souvenirs that the words `` Grand Dieu , sauvez le Roi ! '' were indeed composed by Jean -
Baptiste Lully in gratitude for the survival by Louis XIV of an anal fistula operation . ( The surgical knife purpose - made for the occasion is on display in
the Musée d'histoire de la médecine . ) Allegedly , Lully had set words by Marie de Brinon to music , and Créquy claimed that the tune was later plagiarised by
Handel , and so adopted by the British as `` un de leurs air nationaux '' . ( The entire story might have been intended as a joke . ) Translated into Latin
under the title Domine , Salvum Fac Regem , it became the French anthem until 1792 . After the Battle of Culloden , the Hanover dynasty supposedly adopted this
melody as the British anthem . James Oswald was a possible author of the Thesaurus Musicus , so may have played a part in the history of the song , but is not a
strong enough candidate to be cited as the composer of the tune .
</item 13>

<item 14>
The Glory of Love (song)
Billboard . Retrieved 2012 - 11 - 22 . Jump up ^ `` Billboard R&B Singles Chart '' . Billboard . Retrieved 2016 - 01 - 27 . Preceded by `` Sixty Minute Man ''
by The Dominoes Billboard Best Selling Retail Rhythm & Blues Records number - one single ( The Five Keys version ) September 22 , 1951 Succeeded by `` Sixty
Minute Man '' by The Dominoes Retrieved from `` https://en.wikipedia.org/w/index.php?title=The_Glory_of_Love_(song)&oldid=814898703 '' Categories : 1936 songs
1951 singles Benny Goodman songs Otis Redding songs Songs written by Billy Hill ( songwriter ) Billboard Hot R&B / Hip - Hop Songs number - one singles Paul
McCartney songs Hidden categories : Articles needing additional references from December 2015 All articles needing additional references Music infoboxes with
deprecated parameters Articles with hAudio microformats Talk Contents About Wikipedia Norsk Edit links This page was last edited on 11 December 2017 , at 15 :
51 . About Wikipedia
</item 14>

<item 15>
God Save the Queen
Not in this land alone , But be God 's mercies known From shore to shore : Lord make the nations see That men should brothers be , And form one family The wide
world o'er Official peace version ( edit ) A less militaristic version of the song , titled `` Official peace version , 1919 '' , was first published in the
hymn book Songs of Praise in 1925 . This was `` official '' in the sense that it was approved by the British Privy Council in 1919 . However , despite being
reproduced in some other hymn books , it is largely unknown today . God save our gracious Queen ! Long live our noble Queen ! God save The Queen ! Send her
victorious Happy and glorious Long to reign over us God save the Queen ! One realm of races four Blest more and ever more God save our land ! Home of the brave
and free Set in the silver sea True nurse of chivalry God save our land ! Of many a race and birth From utmost ends of earth God save us all ! Bid strife and
hatred cease Bid hope and joy increase Spread universal peace God save us all !
</item 15>

<item 16>
Let My Love Open the Door
A cover of the song by Stacey Markus is used at the end of episode nine ( `` The Invitation '' ) of the 2015 Netflix original series Grace and Frankie ,
starring Jane Fonda and Lily Tomlin . The song is featured in a Walmart Christmas holiday television commercial which started airing in early December 2017 .
Lethal Weapon ( TV series ) , season 2 , episode 9 `` Fools Rush In '' play the song performed by `` Rogue wave '' ( 2017 ) . References ( edit ) Jump up ^
Unterberger , Richie ( 2012 - 06 - 14 ) . `` Let My Love Open the Door '' . Rolling Stone . Retrieved 2016 - 10 - 16 . Jump up ^ `` Pete Townshend , ' Empty
Glass ' 100 Best Albums of the Eighties '' . Rolling Stone . 1989 - 11 - 16 . Retrieved 2016 - 10 - 16 . ^ Jump up to : Bac-lac.gc.ca ^ Jump up to : `` Let My
Love Open the Door '' . Songfacts.com .
</item 16>

<item 17>
The Glory of Love (song)
Redding 's cover became a top 20 hit and reached number nineteen on the Billboard R&B Songs chart and number sixty on the Billboard Hot 100 . Charts ( edit )
Weekly charts ( edit ) Chart ( 1967 ) Peak position US Billboard Hot 100 60 US Billboard Hot Rhythm & Blues Songs 19 References ( edit ) Jump up ^ Whitburn ,
Joel ( 2004 ) . Top R&B / Hip - Hop Singles : 1942 - 2004 . Record Research . p. 205 . Jump up ^ Propes , Steve ( 1973 ) . Those Oldies But Goodies : A Guide to
50 's Record Collecting . The Macmillan Company , New York . p. 42 . Jump up ^ Whitburn , Joel ( 2004 ) . Top R&B / Hip - Hop Singles : 1942 - 2004 . Record
Research . p. 486 . Jump up ^ `` allmusic ( ( ( Otis Redding > Awards ) ) ) '' . Billboard . Retrieved 2012 - 11 - 22 .
</item 17>

<item 18>
Let My Love Open the Door
Let My Love Open the Door - wikipedia Let My Love Open the Door Jump to : navigation , search `` Let My Love Open the Door '' Single by Pete Townshend from the
album Empty Glass B - side `` Greyhound Girl '' Released June 4 , 1980 ( US ) Format 7 '' Recorded March 1980 Genre Art rock , new wave Length 2 : 44 Label Atco
Records Songwriter ( s ) Pete Townshend Producer ( s ) Pete Townshend ,
</item 18>

<item 19>
The Glory of Love (song)
In 1951 , R&B vocal group , The Five Keys , had their biggest R&B hit with their version of the song , hitting number one on the R&B chart for four
non-consecutive weeks . Although The Five Keys recording sold a reported million copies pressed recordings are very rare .
</item 19>

<item 20>
Joy to the World (Three Dog Night song)
Axton wanted to persuade his record producers to record a new melody he had written and the producers asked him to sing any words to the tune . A member of
Three Dog Night said that the original lyrics to the song were `` Jeremiah was a prophet '' but `` no one liked that '' . When Hoyt Axton performed the song to
the group , two of the three main vocalists -- Danny Hutton and Cory Wells -- rejected the song , but Chuck Negron felt that the band needed a `` silly song ''
to help bring the band back together as a working unit . Negron also felt that the song `` was n't even close to our best record , but it might have been one of
our most honest . '' The song was recorded by Three Dog Night at American Recording Company , produced by Richard Podolor , and engineered by Bill Cooper .
Unlike most Three Dog Night songs recorded at that point , instead of having just the three main vocalists singing harmony , the song was recorded with all
seven members of the band singing . Drummer Floyd Sneed sings the deep lyric `` I wan na tell you '' towards the end of the song .
</item 20>
=== END ITEM id=ccca6bf484dc6d42 ===

=== ITEM id=178205b86610ed2f ===
Gold sentences and facts:
Sentence 0: The Battle of Saipan was a battle of the Pacific campaign of World War II, fought on the island of Saipan in the Mariana Islands from 15 June to 9 July 1944.
  Fact 0.0: The Battle of Saipan was a battle of the Pacific campaign of World War II.
  Fact 0.1: The Battle of Saipan was fought on the island of Saipan in the Mariana Islands.
  Fact 0.2: The Battle of Saipan was fought from 15 June to 9 July 1944.
Sentence 1:  The U.S. 2nd Marine Division, 4th Marine Division, and the Army's 27th Infantry Division, commanded by Lieutenant General Holland Smith, defeated the 43rd Infantry Division of the Imperial Japanese Army, commanded by Lieutenant General Yoshitsugu Saito.
  Fact 1.0: The U.S. 2nd Marine Division, 4th Marine Division, and the Army's 27th Infantry Division were commanded by Lieutenant General Holland Smith.
  Fact 1.1: The U.S. 2nd Marine Division, 4th Marine Division, and the Army's 27th Infantry Division defeated the 43rd Infantry Division of the Imperial Japanese Army.
  Fact 1.2: The 43rd Infantry Division of the Imperial Japanese Army was commanded by Lieutenant General Yoshitsugu Saito.
Sentence 2:  It was fought by American and Filipino forces against Japanese troops in Manila, the capital city of the Philippines.
  Fact 2.0: The battle referred to here was fought by American and Filipino forces against Japanese troops.
  Fact 2.1: The battle referred to here took place in Manila, the capital city of the Philippines.

Retrieved items:
<item 1>
HMHS Ebani
HMHS "Ebani" was a hospital ship serving the Allied forces during World War I.

 "Ebani" was originally a cargo vessel owned by Elder Dempster, one of the United Kingdom's largest shipping companies.

 It was built in 1912 and was the second of its name.

 It had a tonnage of 4,862 tons.
</item 1>

<item 2>
Battle of Attu
The Battle of Attu, which took place from 11–30 May 1943, was a battle fought between forces of the United States, aided by Canadian reconnaissance and
fighter-bomber support, and the Empire of Japan on Attu Island off the coast of the Territory of Alaska as part of the Aleutian Islands Campaign during the
American Theater and the Pacific Theater and was the only land battle of World War II fought on incorporated territory of the United States.

 It is also the only land battle in which Japanese and American forces fought in Arctic conditions.
</item 2>

<item 3>
Algernon Willis
Admiral of the Fleet Sir Algernon Usborne Willis (17 May 1889 – 12 April 1976) was a Royal Navy officer.

 He served in the First World War and saw action at the Battle of Jutland in May 1916.

 He also served in the Second World War as Commander-in-Chief, South Atlantic in which capacity he led actions against German and Japanese raiding ships.

 He continued his war service as Flag Officer commanding 3rd Battle Squadron and Second in command of the Eastern Fleet and then as Flag Officer commanding
Force H, the force which covered North African Operations, the Allied invasion of Sicily in July 1943 and then the Allied invasion of Italy in September 1943.

 He spent the final years of the war as Commander-in-Chief, Levant, in which capacity he conducted naval operations in support of the Dodecanese Campaign, and
then as Second Sea Lord, in which capacity he arranged the manpower for the campaign in the Pacific Ocean against the Imperial Japanese Navy.

 After the war he served as Commander-in-Chief, Mediterranean Fleet, in which role he was faced with unrest in Mandatory Palestine, before he became
Commander-in-Chief, Portsmouth.
</item 3>

<item 4>
Battle of Okinawa
The Battle of Okinawa (Japanese: 沖縄戦 , Hepburn: Okinawa-sen ) (Okinawan: 沖縄戦 , "Uchinaa ikusa " ), codenamed Operation Iceberg, was a major battle of the
Pacific War fought on the island of Okinawa by United States Marine and Army forces against the Imperial Japanese Army and included the largest amphibious
assault in the Pacific War during World War II, the April 1, 1945, invasion of Okinawa itself.

 The 82-day battle lasted from April 1 until June 22, 1945.

 After a long campaign of island hopping, the Allies were planning to use Okinawa, a large island only 340 mi away from mainland Japan, as a base for air
operations for the planned invasion of the Japanese home islands.
</item 4>

<item 5>
List of sunken aircraft carriers
With the advent of heavier-than-air flight, the aircraft carrier has become a decisive weapon at sea.

 In 1911 aircraft began to be successfully launched and landed on ships with the successful flight of a Curtiss Pusher aboard the USS "Pennsylvania".

 The British Royal Navy pioneered the first aircraft carrier as floatplanes, as flying boats under performed compared to traditional land based aircraft.

 The first true aircraft carrier was the HMS "Argus" , launched in late 1917 with a complement of 20 aircraft, a flight deck of 550 ft and 68 ft wide.

 The last aircraft carrier sunk in wartime was the Japanese carrier "Amagi", in Kure Harbour in July 1945.

 The greatest loss of life was the 2,046 killed on the "Akitsu Maru"—a converted passenger liner with a small flight deck, carrying the Imperial Japanese Army's
64th Infantry Regiment.
</item 5>

<item 6>
William K. MacNulty
William Kirk MacNulty (May 22, 1892 - August 3, 1964) was a U. S. Marine with a long and distinguished record.

 He was a young U.S. Marine Corps Second Lieutenant during World War One and saw action at the Battle of the Argonne Forest.

 He served as a captain during the Second U.S. Nicaraguan Campaign (1926–33).

 During the Second World War as Lieutenant Colonel he commanded the U.S. Marine Corps defense of Guam against overwhelming Imperial Japanese forces during the
First Battle of Guam.

 He was incarcerated by the Japanese as a prisoners of war.

 He was promoted to Brigadier General during captivity and retired from military service in 1946.

 He is buried at the Golden Gate National Cemetery in San Bruno, San Mateo County, California.
</item 6>

<item 7>
Battle of Prek Klok II
The Battle of Prek Klok II occurred on March 10, 1967, during Operation Junction City when American military forces were conducting a search and destroy
operation against the Viet Cong forces in Tay Ninh Province west of the capital of South Vietnam, Saigon.

 During the course of the operation they had already had a significant engagement in the Battle of Prek Klok I.

 During the night, Artillery Fire Support Patrol Base II at Prek Klok was attacked by two communist battalions, resulting in a short battle.

 This was the second major battle of Operation Junction City.

 The communists started by mortaring the base and launching anti-tank fire at the armored personnel carriers (APCs) surrounding the base.

 Attacks came from the north and east, followed by an infantry charge out of wooded areas from the southwest.

 With the help of air strikes from nearby planes, as well as artillery and ample supplies flown in by helicopter, the Americans easily repelled the communist
attack, which consisted of two battalions.

 The Americans killed 197 communists but lost only three of their men.
</item 7>

<item 8>
Battle of Manila (1945)
The Battle of Manila (February 3, 1945 – March 3, 1945) was a major battle of the Philippine campaign of 1944-45, during the Second World War.

 It was fought by American and Filipino forces against Japanese troops in Manila, the capital city of the Philippines.

 The month-long battle, which resulted in the death of over 100,000 civilians and the complete devastation of the city, was the scene of the worst urban
fighting in the Pacific theater.

 Japanese forces committed mass murder against Filipino civilians during the battle.

 Along with massive loss of life, the battle also destroyed architectural and cultural heritage dating back to the city's foundation.

 The battle ended the almost three years of Japanese military occupation in the Philippines (1942–1945).

 The city's capture was marked as General Douglas MacArthur's key to victory in the campaign of reconquest.
</item 8>

<item 9>
Battle of Manila (1898)
The Battle of Manila, sometimes called the Mock Battle of Manila, was a land engagement which took place in Manila on August 13, 1898, at the end of the
Spanish–American War, four months after the decisive victory by Commodore Dewey's Asiatic Squadron at the Battle of Manila Bay.

 The belligerents were Spanish forces led by Governor-General of the Philippines Fermín Jáudenes, and American forces led by United States Army Brigadier
General Wesley Merritt and United States Navy Commodore George Dewey.

 American forces were supported by units of the Philippine Revolutionary Army, led by Emilio Aguinaldo.
</item 9>

<item 10>
Battle of Guam (1941)
The First Battle of Guam was an engagement during the Pacific War in World War II, and took place from 8 December to 10 December 1941 on Guam in the Mariana
Islands between Japan and the United States.

 The American garrison was defeated by Japanese forces on 10 December, which resulted in an occupation until the Second Battle of Guam in 1944.
</item 10>

<item 11>
Battle of Guam (1944)
The Second Battle of Guam (21 July – 10 August 1944) was the American recapture of the Japanese-held island of Guam, a U.S. territory in the Mariana Islands
captured by the Japanese from the U.S. in the 1941 First Battle of Guam during the Pacific campaign of World War II.
</item 11>

<item 12>
Arthur Power
Admiral of the Fleet Sir Arthur John Power (12 April 1889 – 28 January 1960) was a Royal Navy officer.

 He took part in the First World War as a gunnery officer and saw action in the Dardanelles Campaign.

 During the inter-war years he commanded the gunnery school at HMS "Excellent" and then the aircraft carrier HMS "Ark Royal" .

 During the Second World War he played a leading role in the planning for the Allied invasion of Sicily and for the Allied invasion of Italy and then commanded
the naval forces for the actual landing of V Corps at Taranto in Italy in September 1943.

 He went on to be Commander-in-Chief of the East Indies Fleet in the closing stages of the war and conducted naval strikes on the Imperial Japanese Army in
Borneo and Malaya.

 After the War he became Second Sea Lord and Chief of Naval Personnel, Commander-in-Chief, Mediterranean Fleet and then Commander-in-Chief, Portsmouth.
</item 12>

<item 13>
Battle of Bataan
The surrender at Bataan, with 76,000 soldiers surrendering in the Philippines altogether, was the largest in American and Filipino military histories, and was
the largest United States surrender since the American Civil War's Battle of Harper's Ferry.

 Soon afterwards, Filipino and American prisoners of war were forced into the Bataan Death March.
</item 13>

<item 14>
Battle of Manila (1574)
The Battle of Manilla (1574) was a battle in the Manila area mainly in the location of what is now Parañaque between Chinese pirates, led by Limahong and the
Spanish colonial forces and their native allies.

 The battle occurred on November 29, 1574 when Limahong's fleet landed in the town of Parañaque and from there, began to assault the fortifications of
Intramuros.

 Initially, the inhabitants where disorganized and Limahong's forces routed them.

 Furthermore, the Chinese killed the Master-of-Camp of the Spanish, Martin De Goiti.

 This caused them to delay their assault on Manila as Martin de Goiti's house was an obstacle in their march.

 However, upon the arrival of a certain Filipino hero called, Galo, resistance started to organize.

 Under Galo's command, they were able to resist China-born Limahong until Mexico-born Juan de Salcedo arrived from Ilocos with 300 Ilocano Warriors and Limahong
was defeated and eventually forced to retreat.

 Thereafter Limahong abandoned his plans to invade Manila and instead, set up a temporary kingdom in Pangasinan.
</item 14>

<item 15>
Pennsylvania Route 145
Pennsylvania Route 145 (PA 145) is a 20.89 mi long north–south state highway in the Lehigh Valley area of eastern Pennsylvania.

 It connects Interstate 78 (I-78) and PA 309 in Lanark, Lehigh County to PA 248 in Weiders Crossing, Northampton County.

 PA 145 is the main north-south arterial into Allentown, the third-largest city in the state.

 The route enters the city on South 4th Street and follows multiple streets to downtown, where it follows the one-way pair of 6th Street northbound and 7th
Street southbound.

 North of Allentown in Whitehall Township, a seven-mile (11.2 km) portion of PA 145 is known as MacArthur Road, named in honor of General Douglas MacArthur.

 MacArthur Road is a divided highway; between U.S. Route 22 (US 22) and Eberhart Road, it is six lanes wide with a Jersey barrier and jughandles while the
remainder of the road a four-lane divided highway.

 MacArthur Road is the location of the main commercial center of the Lehigh Valley.
</item 15>

<item 16>
Operation Kikusui
Operation Kikusui (菊水作戦 , Kikusui sakusen ) was a series of suicidal air attacks by Imperial Japanese forces during the Battle of Okinawa against Allied fleets
in the waters around Okinawa, as part of Operation Ten-Go.

 The name of the operation, "Kikusui", comes from the hata-jirushi of the samurai Kusunoki Masashige.
</item 16>

<item 17>
Battle of Bataan
The Battle of Bataan (7 January – 9 April 1942) represented the most intense phase of Imperial Japan's invasion of the Philippines during World War II.

 In January 1942, forces of the Imperial Japanese Army and Navy invaded Luzon along with several islands in the Philippine Archipelago after the bombing of the
American naval base at Pearl Harbor.

 The commander-in-chief of all Filipino and American forces in the islands, General Douglas MacArthur, consolidated all of his Luzon-based units on the Bataan
Peninsula to fight against the Japanese invaders.

 By this time, the Japanese controlled nearly all of Southeast Asia.

 The Bataan peninsula and the island of Corregidor were the only remaining Allied strongholds in the region.

 Despite a lack of supplies, Filipino and American forces managed to fight the Japanese for three months, engaging them initially in a fighting retreat
southward.

 As the combined Filipino and American forces made a last stand, the delay cost the Japanese valuable time and prevented immediate victory across the Pacific.
</item 17>

<item 18>
Japanese 20mm Cannon Blockhouse
The Japanese 20mm Cannon Blockhouse is one of many relics of World War II on the island of Saipan in the Northern Mariana Islands.

 It is a concrete blockhouse, semi-circular in shape with a diameter of about 6 m .

 Its walls are 1.22 m thick with four firing ports large enough to accommodate 20mm cannons, originally equipped with steel sliding shutters.

 A steel door 25 mm thick provides access to the structure at the rear, sheltered by a concrete wall and covered defensively by a machine gun port.

 The blockhouse is located near the center of what is locally called Big Agingan Beach (Unai Dankulo Agingan), on the south coast of the island, about 20 m from
the shore.

 It was built in some haste by the Japanese forces defending Saipan in 1944, and was captured by Allied forces early in the Battle of Saipan.
</item 18>

<item 19>
Battle of Saipan
The Battle of Saipan was a battle of the Pacific campaign of World War II, fought on the island of Saipan in the Mariana Islands from 15 June to 9 July 1944.

 The Allied invasion fleet embarking the expeditionary forces left Pearl Harbor on 5 June 1944, the day before Operation Overlord in Europe was launched.

 The U.S. 2nd Marine Division, 4th Marine Division, and the Army's 27th Infantry Division, commanded by Lieutenant General Holland Smith, defeated the 43rd
Infantry Division of the Imperial Japanese Army, commanded by Lieutenant General Yoshitsugu Saito.
</item 19>

<item 20>
George McMillin
George Johnson McMillin (November 25, 1889 – August 29, 1983 ) was a United States Navy Rear Admiral who served as the 38th and final Naval Governor of Guam.

 He graduated from the United States Naval Academy in 1911 and served as an officer during four separate conflicts: World War I, the occupation of the Dominican
Republic, the United States occupation of Veracruz, and World War II.

 He served on the staff of both the Naval Academy and the Naval War College as well.

 He is most remembered as the commander who surrendered Guamanian forces to a much larger Japanese force during the First Battle of Guam, only the second battle
of World War II involving the United States.

 He had previously evacuated all but one civilian American citizen from the island and attempted to rebuild defenses after a strong typhoon devastated the
island the year before.

 On December 8, 1941, Japanese forces invaded Guam and McMillin surrendered two days later.

 He spent the rest of the war at various Japanese prisoner of war camps.
</item 20>
=== END ITEM id=178205b86610ed2f ===

=== ITEM id=2320cbdbf98456ed ===
Gold sentences and facts:
Sentence 0: Age of Chance were a British alternative rock-dance crossover band from Leeds, England active from 1985 to 1991.
  Fact 0.0: Age of Chance was a British alternative rock-dance crossover band.
  Fact 0.1: Age of Chance was from Leeds, England.
  Fact 0.2: Age of Chance was active from 1985 to 1991.
Sentence 1: Vector was a rock band formed in Sacramento, California in the early 1980s by Jimmy Abegg, Steve Griffith and Charlie Peacock.
  Fact 1.0: Vector was a rock band.
  Fact 1.1: Vector was formed in Sacramento, California.
  Fact 1.2: Vector was formed in the early 1980s.
  Fact 1.3: Vector was formed by Jimmy Abegg.
  Fact 1.4: Vector was formed by Steve Griffith.
  Fact 1.5: Vector was formed by Charlie Peacock.

Retrieved items:
<item 1>
Transstadial transmission
Transstadial transmission occurs when a pathogen remains with the vector from one life stage ("stadium") to the next.

 For example, the bacteria "Borrelia burgdorferi", the causative agent for Lyme disease, infects the tick vector as a larva, and the infection is maintained
when it molts to a nymph and later develops as an adult.

 This type of transmission is seen in other parasites like viruses or "Rickettsia".

 In addition to ticks, mites are another common vector.

 Some sources consider transstadial transmission a type of horizontal transmission, whereas other sources consider it vertical or partial vertical transmission.
</item 1>

<item 2>
Word2vec
Word2vec is a group of related models that are used to produce word embeddings.

 These models are shallow, two-layer neural networks that are trained to reconstruct linguistic contexts of words.

 Word2vec takes as its input a large corpus of text and produces a vector space, typically of several hundred dimensions, with each unique word in the corpus
being assigned a corresponding vector in the space.

 Word vectors are positioned in the vector space such that words that share common contexts in the corpus are located in close proximity to one another in the
space.
</item 2>

<item 3>
Three Ages
Three Ages is a 1923 black-and-white American feature-length silent comedy film starring comedian Buster Keaton and Wallace Beery.

 The first feature Keaton wrote, directed, produced, and starred in (unlike "The Saphead" (1920), in which he only acted), Keaton structured the film like three
inter-cut short films.

 The structure also worked as a satire of D. W. Griffith's 1916 film "Intolerance".

 The film was shot in this manner as a kind of insurance for the studio.

 While Keaton was a proven success in the short film medium, he had yet to prove himself as a feature-length star.

 Had the project flopped, the film would have been broken into three short films, each covering one of the 'Ages.'
</item 3>

<item 4>
Vektroid
Ramona Andra Xavier (born August 19, 1992, known by her primary alias Vektroid) is an American electronic musician from Portland, Oregon.

 She has released music under her primary Vektroid alias, as well as others, such as dstnt, Laserdisc Visions, New Dreams Ltd., Macintosh Plus, Virtual
Information Desk, and PrismCorp Virtual Enterprises.

 Xavier played a prominent role in the popularization of the vaporwave subgenre with the release of her only studio album under her Macintosh Plus alias,
"Floral Shoppe", in 2011.

 The album helped popularize the vaporwave genre throughout the Internet.

 Since then, she has continued to release music through Bandcamp and other online platforms, and has recently collaborated with rapper Siddiq on two albums,
"Midnight Run" and "Palacio Del Rio" (both from 2016).
</item 4>

<item 5>
New Valley LLC
New Valley LLC is an investment company owned by Vector Group.

 Western Union was renamed New Valley in the early 1990s as the corporate parent of all Western Union related businesses.

 In 1994, New Valley sold its Western Union businesses to First Financial Management (later acquired by First Data) for $1.2 Billion.

 After more than 100 years of being a publicly traded entity, New Valley became a wholly owned subsidiary of Vector Group on December 13, 2005 when Vector Group
acquired the remaining 42.3% of New Valley's common shares that it did not already own.

 New Valley presently has a 70% stake in Douglas Elliman Realty, the largest residential real estate brokerage in the New York metropolitan area.

 The company also has stakes in various hotels and golf courses in the United States.

 In conjunction with the spin-off of its Ladenburg Thalmann subsidiary New Valley retained a 7.6% stake in Ladenburg Thalmann Financial Services, an investment
bank and stock brokerage based in Miami.
</item 5>

<item 6>
Jerry Adams
Jerry McKee Adams, FAA, FRS (born 17 June 1940) is an Australian-American molecular biologist whose research into the genetics of haemopoietic differentiation
and malignancy, led him and his wife, Professor Suzanne Cory, to be the first two scientists to pioneer gene cloning techniques in Australia, and to
successfully clone mammalian genes.
</item 6>

<item 7>
Age of Chance
Age of Chance were a British alternative rock-dance crossover band from Leeds, England active from 1985 to 1991.

 They were perhaps most known for their mutant metallic cover of Prince's "Kiss" which topped the UK Indie Chart in 1986, and peaked at No. 50 in the UK Singles
Chart in January the following year.

 Despite signing for major label Virgin, and being favourites with the UK music press, they never enjoyed a major hit in the UK, although "Don't Get Mad… Get
Even" reached No. 8 on the US "Billboard" Hot Dance/Club Play chart.
</item 7>

<item 8>
Kinetic Records
Kinetic Records was a New York City-based record label founded by Steve Lau (founding member of Sire Records act the Ocean Blue), that launched the careers of
artists and DJs such as Paul Oakenfold, BT, Ray Munns, Deepsky, Kosheen, Tilt, Timo Maas, Grace, Sandra Collins, Billy Thermal, Binary Finary, and Shpongle.

 Other successful artists on the label included Ash, Sasha and John Digweed, South, Faithless, DJ DAN, LTJ Bukem, Dario G, Luomo, Infected Mushroom, Max Graham,
Dave Ralph Music Instructor, and Hybrid.

 It was also well known for its Tranceport series, of which Paul Oakenfold's first installment is considered to be the breakthrough record for the trance genre
with the highest sales of any mix compilation.

 The release of Sasha's Airdrawndagger and Sasha and Digweed's mix compilation "Communicate" were also big releases for the label.

 Kinetic was the exclusive distributor of the Perfecto label in the US as well as the Another Late Night compilation series, which featured Howie B., Fila
Brazillia, and Rae and Christian.
</item 8>

<item 9>
Graph query row:
band: Age of Chance
bandLabels: ['__KGBuilder__', '__Entity__', 'Organization']
relatedBand: Vector
relatedBandLabels: ['__KGBuilder__', '__Entity__', 'Organization']
directRelationship: None
sharedEntity: None
firstRelationship: None
secondRelationship: None
</item 9>

<item 10>
AES+F
AES+F is an artist collective of four Russian artists: Tatiana Arzamasova (1955), Lev Evzovich (1958), Evgeny Svyatsky (1957), and Vladimir Fridkes (1956).

 It was first formed as AES Group in 1987 by Arzamasova, Evzovich, and Svyatsky, becoming AES+F when Fridkes joined in 1995.

 The collective works in photography, video, installation, and animation, as well as more traditional media, such as painting, drawing, and sculpture.

 AES+F's early work included performance, installation, painting, and illustration.

 Well known for their monumental video-art installations that Gareth Harris describes as "monumental painting set in motion", AES+F create grand visual
narratives that explore contemporary global values, vices and conflicts.
</item 10>

<item 11>
Christopher Evans (author)
Christopher Evans (born 1951 in Tredegar, Wales) is a British science fiction writer and children's author.

 His novels include "Capella's Golden Eyes" (1980), "The Insider" (1981), "Mortal Remains" (1995) and "Ice Tower" (2000).

 He is the co-editor (with Robert Holdstock) of three original SF anthologies, "Other Edens" (1987), "Other Edens II" (1988) and "Other Edens III" (1989).
</item 11>

<item 12>
King Electric
King Electric is Chris Isepp and Peter Hartwig.

 They took their first musical attempts at the end of 1980s / beginning 1990s and first met each other at the upcoming and flourishing Viennese techno scene
back in '92.

 While Hartwig was touring with the well known noise-pop band the Basket Boys, Isepp made first attentions as Electro DJ & Producer.
</item 12>

<item 13>
Multivariate random variable
In probability, and statistics, a multivariate random variable or random vector is a list of mathematical variables each of whose value is unknown, either
because the value has not yet occurred or because there is imperfect knowledge of its value.

 The individual variables in a random vector are grouped together because they are all part of a single mathematical system — often they represent different
properties of an individual statistical unit.

 For example, while a given person has a specific age, height and weight, the representation of these features of "an unspecified person" from within a group
would be a random vector.

 Normally each element of a random vector is a real number.
</item 13>

<item 14>
Vector (band)
Vector was a rock band formed in Sacramento, California in the early 1980s by Jimmy Abegg, Steve Griffith and Charlie Peacock.

 The band had several drummers over the years, including Aaron Smith and Bruce Spencer, both of whom also played drums for The 77s.
</item 14>

<item 15>
Viceland (Canada)
Viceland is a Canadian English language Category A specialty channel.

 Owned by Rogers Media, it is a Canadian version of Vice Media's Viceland network, and broadcasts lifestyle-oriented documentary and reality series aimed
towards a young adult demographic.
</item 15>

<item 16>
A Wind in the Door
A Wind in the Door is a young adult science fantasy novel by Madeleine L'Engle.

 It is a companion book to "A Wrinkle in Time", and part of the Time Quintet.
</item 16>

<item 17>
Scalar multiplication
In mathematics, scalar multiplication is one of the basic operations defining a vector space in linear algebra (or more generally, a module in abstract
algebra).

 In common geometrical contexts, scalar multiplication of a real Euclidean vector by a positive real number multiplies the magnitude of the vector without
changing its direction.

 The term "scalar" itself derives from this usage: a scalar is that which scales vectors.

 Scalar multiplication is the multiplication of a vector by a scalar (where the product is a vector), and must be distinguished from inner product of two
vectors (where the product is a scalar).
</item 17>

<item 18>
Tom Clancy's Net Force Explorers: High Wire
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 18>

<item 19>
V404 Cygni
V404 Cygni is a microquasar and a binary system consisting of a black hole with a mass of about and an early K companion star of mass slightly smaller than the
Sun in the constellation of Cygnus.

 The star and the black hole orbit each other every at fairly close range.

 Due to their proximity and the intense gravity of the black hole, the companion star loses mass to an accretion disk around the black hole and ultimately to
the black hole itself.
</item 19>

<item 20>
Chao (Sonic)
Chao ( ; Japanese: チャオ ) are fictional life forms in the "Sonic the Hedgehog" video game series published by Sega.

 They are small, childlike creatures that go through a complex life cycle and exist in several visual forms depending on how they are raised.

 Developer Sonic Team incorporated Chao into the games to encourage players to explore levels and support the good–evil dichotomy of "Sonic Adventure 2".
</item 20>
=== END ITEM id=2320cbdbf98456ed ===
