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

This file has 3 items.

=== ITEM id=bec5edccbd4d7e6a ===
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
Prime Minister of Australia
Belarus Belgium Belize Bermuda Bhutan Bosnia and Herzegovina Brazil Bulgaria Burkina Faso Cambodia Cameroon Canada Cape Verde Central African Republic Chad
Congo ( Kinshasa ) Cook Islands Croatia Cuba Curaçao Northern Cyprus Czech Republic Denmark Djibouti Dominica East Timor Egypt Equatorial Guinea Estonia Faroe
Islands Fiji Finland France Ghana Georgia Greece Greenland Grenada Guinea Guyana Haiti Hungary Iceland India Indonesia Iran Iraq Ireland Israel Italy Jamaica
Japan Jordan Kazakhstan Kenya North Korea South Korea Kosovo Kuwait Kyrgyzstan Laos Latvia Lebanon Lithuania Luxembourg Macedonia Malaysia Malta Mauritius
Moldova Mongolia Montenegro Morocco Myanmar ( Burma ) Nagorno - Karabakh Namibia Nepal Netherlands New Zealand Niue Norway Pakistan Papua New Guinea Peru
Philippines Poland Portugal Qatar Romania Russia Rwanda Saint Kitts and Nevis Saint Lucia Saint Vincent and the Grenadines Samoa São Tomé and Principe Saudi
Arabia Senegal Serbia Seychelles Singapore Sint Maarten Slovakia Slovenia Solomon Islands Somalia South Africa South Ossetia Spain Sri Lanka Sudan Swaziland
Sweden Syria Taiwan ( Republic of China ) Tajikistan Tanzania Thailand Tonga Trinidad and Tobago Tunisia Turkmenistan Turkey Turks and Caicos Islands Tuvalu
Uganda Ukraine United Arab Emirates United Kingdom Uzbekistan Vanuatu Vietnam Yemen Western Sahara Zambia Zimbabwe Retrieved from
</item 1>

<item 2>
Economy of India
2005 ) 7th ( 2009 ) 8th ( 2011 ) 9th ( 2013 ) 10th ( 2015 ) People Roberto Azevêdo ( Director - General ) Pascal Lamy Supachai Panitchpakdi Alejandro Jara Rufus
Yerxa Members Afghanistan Albania Algeria Angola Antigua and Barbuda Argentina Armenia Australia Bahrain Bangladesh Barbados Belize Benin Bolivia Botswana
Brazil Brunei Burkina Faso Burma Burundi Cambodia Cameroon Canada Cape Verde Central African Republic Chad Chile China Colombia Democratic Republic of the Congo
Republic of the Congo Costa Rica Côte d'Ivoire Cuba Djibouti Dominica Dominican Republic Ecuador Egypt El Salvador Fiji Gabon The Gambia Georgia Ghana Grenada
Guatemala Guinea Guinea - Bissau Guyana Haiti Honduras Hong Kong Iceland India Indonesia Israel Jamaica Japan Jordan Kazakhstan Kenya South Korea Kuwait
Kyrgyzstan Laos Lesotho Liberia Liechtenstein Macau Macedonia Madagascar Malawi Malaysia Maldives Mali Mauritania Mauritius Mexico Moldova Mongolia Montenegro
Morocco Mozambique Namibia Nepal New Zealand Nicaragua Niger Nigeria Norway Oman Pakistan Panama Papua New Guinea Paraguay Peru Philippines Qatar Russia Rwanda
St. Kitts and Nevis St. Lucia St.
</item 2>

<item 3>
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
</item 3>

<item 4>
Economy of India
The total bank deposits increased from ₹ 59.1 billion ( US $910 million ) in 1970 -- 71 to ₹ 38,309.22 billion ( US $590 billion ) in 2008 -- 09 . Despite an
increase of rural branches -- from 1,860 or 22 % of the total in 1969 to 30,590 or 42 % in 2007 -- only 32,270 of 500,000 villages are served by a scheduled
bank . India 's gross domestic savings in 2006 -- 07 as a percentage of GDP stood at a high 32.8 % . More than half of personal savings are invested in physical
assets such as land , houses , cattle , and gold . The government - owned public - sector banks hold over 75 % of total assets of the banking industry , with
the private and foreign banks holding 18.2 % and 6.5 % respectively . Since liberalisation , the government has approved significant banking reforms .
</item 4>

<item 5>
Agriculture in India
( R&AW ) Military Army Navy Air Force Politics Censorship Elections Nationalism Parliament Lok Sabha Rajya Sabha Political parties INC BJP BSP CPI CPM NCP
Reservations Scandals Scheduled groups Secularism Economy Companies BSE SENSEX CNX Nifty Government - owned companies List of companies Governance Ministry of
Finance Finance ministers Ministry of Commerce and Industry Commerce ministers Finance Commission Planning Commission Economic Advisory Council Central
Statistical Office Securities and Exchange Board of India Enforcement Directorate Foreign trade Remittances Taxation Subsidies Industrial licensing Voluntary
guidelines NITI Aayog Make in India FDI in India Currency Indian rupee History Historical exchange rates data of the Indian rupee Coinage Reserve Bank of India
Governors India Government Mint Financial services Banking Banks Insurance Foreign exchange reserves Bombay Stock Exchange National Stock Exchange Multi
Commodity Exchange Bullion Black money History Economic Development Economic liberalisation Licence Raj Green revolution Government initiatives Numbering system
People Billionaires Businesspeople Demography Income Poverty Labour law Pensions EPFO NPS PPF States Andhra Pradesh Assam Bihar Goa Gujarat Haryana Himachal
Pradesh Jammu and Kashmir Karnataka Kerala Madhya Pradesh Maharashtra Manipur Mizoram Nagaland Odisha Punjab Rajasthan Tamil Nadu Telangana Uttarakhand Uttar
Pradesh West Bengal Sectors Agriculture
</item 5>

<item 6>
Bond (finance)
situation Squeeze out Staggered board of directors Stock swap Super-majority amendment Tag - along right Takeover Reverse Tender offer Leverage Debt
restructuring Debtor - in - possession financing Financial sponsor Leveraged buyout Leveraged recapitalization High - yield debt Private equity Project finance
Valuation Accretion / dilution analysis Adjusted present value Associate company Business valuation Conglomerate discount Cost of capital Weighted average
Discounted cash flow Economic Value Added Enterprise value Fairness opinion Financial modeling Free cash flow Free cash flow to equity Market value added
Minority interest Modigliani -- Miller theorem Net present value Pure play Real options Residual income Stock valuation Sum - of - the - parts analysis Tax
shield Terminal value Valuation using multiples List of investment banks Outline of finance Debt Instruments Bonds Corporate Debenture Government Municipal
Loans Business loan Consumer lending Loan shark Payday loan Predatory lending Usury Management Bankruptcy Consolidation Management plan Relief Restructuring
Debt - snowball method Debtor - in - possession ( DIP ) financing Loan guarantee Collection Evasion Bad debt Charge - off Collection agency Compliance Debt
bondage Debtors ' prison Distraint Garnishment Phantom debt Strategic default Tax refund interception Markets Consumer Corporate Government Municipal Venture
Buyer Deposit account Fixed income Money market Securitization
</item 6>

<item 7>
Economy of India
Assam Bihar Delhi Goa Gujarat Haryana Himachal Pradesh Jammu and Kashmir Karnataka Kerala Madhya Pradesh Maharashtra Mizoram Odisha Punjab Rajasthan Tamil Nadu
Telangana Uttarakhand Uttar Pradesh West Bengal Sectors Agriculture Livestock Fishing Automotive Defence Construction Education Energy Nuclear Solar Wind
Entertainment Forestry Gambling Healthcare Information technology Media Cinema Television Printing Mining Coal Iron and Steel Pharmaceuticals Pulp and paper
Retail Science and technology Biotechnology Telecommunications Textiles Tourism Transport Aviation Civil Ports Rail Utilities Electricity Water Commons
Wikiquotes Links to related articles Economy of Asia Sovereign states Afghanistan Armenia Azerbaijan Bahrain Bangladesh Bhutan Brunei Cambodia China Cyprus East
Timor ( Timor - Leste ) Egypt Georgia India Indonesia Iran Iraq Israel Japan Jordan Kazakhstan North Korea South Korea Kuwait Kyrgyzstan Laos Lebanon Malaysia
Maldives Mongolia Myanmar Nepal Oman Pakistan Philippines Qatar Russia Saudi Arabia Singapore Sri Lanka Syria Tajikistan Thailand Turkey Turkmenistan United
Arab Emirates Uzbekistan Vietnam Yemen States with limited recognition Abkhazia Artsakh Northern Cyprus Palestine South Ossetia Taiwan Dependencies and other
territories British Indian Ocean Territory Christmas Island Cocos ( Keeling ) Islands Hong Kong Macau Life in India Arts and Entertainment Caste Cinema
Citizenship Climate Cuisine Culture Corruption Demographics Economy Education Ethnic relations Flag Geography Government History Holidays Languages Law Police
Politics
</item 7>

<item 8>
United Kingdom corporation tax
United Kingdom corporation tax - wikipedia United Kingdom corporation tax Jump to : navigation , search Throughout this article , the unqualified term `` pound
'' and the £ symbol refer to the Pound sterling . UK Corporation Tax Receipts from 1999 - 2016 , both in absolute terms and as % of GDP . Taxation in the United
Kingdom UK Government Departments HM Treasury HM Revenue and Customs UK Government VAT Income tax National Insurance Corporation tax Capital gains tax Motoring
taxes Inheritance tax Stamp duty Insurance Premium Tax Air Passenger Duty PAYE Scottish Government Revenue Scotland Scottish income tax Land and Buildings
Transaction Tax Scottish Landfill Tax Air Departure Tax Welsh Government Welsh Revenue Authority Land Transaction Tax Landfill Disposals Tax Local Government
Council Tax Domestic rates in Northern Ireland Business rates in England Business rates in Wales Business rates in Scotland Business rates in Northern Ireland
In the United Kingdom , corporation tax is a corporate tax levied in the United Kingdom on the profits made by UK - resident companies and on the profits of
entities registered overseas with permanent establishments in the UK . Until 1 April 1965 , companies were taxed at the same income tax rates as individual
taxpayers , with an additional profits tax levied on companies .
</item 8>

<item 9>
List of banks in Bangladesh
Central Bank of Bangladesh . Retrieved 7 February 2018 . ( hide ) List of banks in Asia Sovereign states Afghanistan Armenia Azerbaijan Bahrain Bangladesh
Bhutan Brunei Cambodia China Cyprus East Timor ( Timor - Leste ) Egypt Georgia India Indonesia Iran Iraq Israel Japan Jordan Kazakhstan North Korea South Korea
Kuwait Kyrgyzstan Laos Lebanon Malaysia Maldives Mongolia Myanmar Nepal Oman Pakistan Philippines Qatar Russia Saudi Arabia Singapore Sri Lanka Syria Tajikistan
Thailand Turkey Turkmenistan United Arab Emirates Uzbekistan Vietnam Yemen States with limited recognition Abkhazia Artsakh Northern Cyprus Palestine South
Ossetia Taiwan Dependencies and other territories British Indian Ocean Territory Christmas Island Cocos ( Keeling ) Islands Hong Kong Macau Retrieved from ``
https://en.wikipedia.org/w/index.php?title=List_of_banks_in_Bangladesh&oldid=832850714 '' Categories : Lists of companies of Bangladesh Lists of banks by
country Banks of Bangladesh Lists of banks Talk Contents About Wikipedia বাংলা Edit links This page was last edited on 28 March 2018 , at 10 : 02 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 9>

<item 10>
Bond (finance)
dollar - denominated bond issued by a non-U.S. entity outside the U.S Baklava bond , a bond denominated in Turkish Lira and issued by a domestic or foreign
entity in the Turkish market Yankee bond , a US dollar - denominated bond issued by a non-US entity in the US market Kangaroo bond , an Australian dollar -
denominated bond issued by a non-Australian entity in the Australian market Maple bond , a Canadian dollar - denominated bond issued by a non-Canadian entity in
the Canadian market Masala bonds an Indian rupee denominated bond issued outside India . Samurai bond , a Japanese yen - denominated bond issued by a
non-Japanese entity in the Japanese market Uridashi bond , a non-yen - denominated bond sold to Japanese retail investors . Shibosai Bond , a private placement
bond in the Japanese market with distribution limited to institutions and banks . Shogun bond , a non-yen - denominated bond issued in Japan by a non-Japanese
institution or government Bulldog bond , a pound sterling - denominated bond issued in London by a foreign institution or government .
</item 10>

<item 11>
List of banks in Bangladesh
National Finance Limited National Housing Finance and Investments Limited People 's Leasing and Financial Services Limited Phoenix Finance and Investments
Limited Premier Leasing & Finance Limited Prime Finance & Investment Limited Reliance Finance Limited Saudi - Bangladesh Industrial & Agricultural Investment
Company Limited SEAF Bangladesh Venture Limited The UAE - Bangladesh Investment Company Limited Union Capital Limited United Finance Limited Uttara Finance and
Investments Limited Specialized Financial Institutions ( Semi Formal Sector ) ( edit ) House Building Financial Corporation ( HBFC ) Palli Karma Sahayak
Foundation ( PKSF ) References ( edit ) ^ Jump up to : `` Financial System '' . Central Bank of Bangladesh . Retrieved 9 August 2016 . Jump up ^ `` Relevant
links '' . Central Bank of Bangladesh . Retrieved 7 February 2018 .
</item 11>

<item 12>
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
</item 12>

<item 13>
Economy of India
The Indian money market is classified into the organised sector , comprising private , public and foreign - owned commercial banks and cooperative banks ,
together known as ' scheduled banks ' ; and the unorganised sector , which includes individual or family - owned indigenous bankers or money lenders and
non-banking financial companies . The unorganised sector and microcredit are preferred over traditional banks in rural and sub-urban areas , especially for
non-productive purposes such as short - term loans for ceremonies . Prime Minister Indira Gandhi nationalised 14 banks in 1969 , followed by six others in 1980
, and made it mandatory for banks to provide 40 % of their net credit to priority sectors including agriculture , small - scale industry , retail trade and
small business , to ensure that the banks fulfilled their social and developmental goals . Since then , the number of bank branches has increased from 8,260 in
1969 to 72,170 in 2007 and the population covered by a branch decreased from 63,800 to 15,000 during the same period .
</item 13>

<item 14>
List of banks in Bangladesh
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 14>

<item 15>
Migration in China
Executive Council Shanghai Stock Exchange ( SSE Composite Index ) Shenzhen Stock Exchange ( SZSE Component Index ) Dalian Commodity Exchange Shanghai Metal
Exchange Zhengzhou Commodity Exchange Hedge fund industry Accounting Government institutions National Development and Reform Commission Ministry of Finance
Ministry of Commerce Ministry of Industry and Information Technology SASAC State Administration for Industry and Commerce State Administration of Taxation All -
China Federation of Trade Unions China Council for the Promotion of International Trade General Administration of Customs China Banking Regulatory Commission
China Securities Regulatory Commission China Insurance Regulatory Commission State Administration of Foreign Exchange Statistics All - China Federation of
Industry and Commerce CITIC Group China Investment Corporation National Energy Commission China - Africa Development Fund Development International rankings
Social welfare Poverty Corruption Standard of living Foreign aid Urbanization Internal migration Emigration Rural credit cooperative National economic
initiatives Belt and Road Initiative Go Out policy Made in China 2025 National Innovative Enterprises Youth Business China Regional economic initiatives Pearl
River Delta Economic Zone Bohai Economic Rim China Western Development Rise of Central China Plan Northeast China Revitalization Western Taiwan Straits Economic
Zone Yangtze River Delta Economic Zone Beibu Gulf Economic Rim Central Plains Economic Zone Closer Economic Partnership Arrangements ( Hong Kong ) Mainland and
Macau Closer Economic Partnership Arrangement Events 2005 -- 2011 property bubble
</item 15>

<item 16>
List of banks in Bangladesh
List of banks in Bangladesh - wikipedia List of banks in Bangladesh Jump to : navigation , search The banking sector in Bangladesh consists of several types of
institution : Contents ( hide ) 1 Central bank 2 Scheduled Banks 3 State Owned Banks 4 Private Commercial Banks 5 Islamic Commercial Private Banks 6 Foreign
Commercial Banks 7 Non-Scheduled Banks 8 Non Bank Financial Institutions 9 Specialized Financial Institutions ( Semi Formal Sector ) 10 References Central Bank
( edit ) Bangladesh Bank is the central bank of Bangladesh and the chief regulatory authority in the banking sector . Pursuant to Bangladesh Bank Order , 1972
the Government of Bangladesh reorganized the Dhaka Branch of the State Bank of Pakistan as the central bank of the country , and named it Bangladesh Bank with
retrospective effect from 16 December 1971 . Scheduled banks ( edit ) Secheduled Banks are licensed under the Bank Company Act , 1991 ( Amended up to 2013 ) .
State Owned Banks ( edit ) Sonali Bank Ltd . Janata Bank Ltd . Agrani Bank Ltd . Rupali Bank Ltd . Bangladesh Krishi Bank Bangladesh Development Bank Limited .
</item 16>

<item 17>
List of banks in Bangladesh
Rupali Bank Ltd . Bangladesh Krishi Bank Bangladesh Development Bank Limited . Basic Bank Limited Private Commercial Banks ( edit ) AB Bank Limited Bangladesh
Commerce Bank Limited Bank Asia Limited Bengal Bank Limited BRAC Bank Limited City Bank Limited Dhaka Bank Limited Dutch - Bangla Bank Limited Eastern Bank
Limited IFIC Bank Limited Jamuna Bank Limited Meghna Bank Limited Mercantile Bank Limited Midland Bank Modhumoti Bank Limited Mutual Trust Bank Limited National
Bank Limited National Credit & Commerce Bank Limited NRB Bank Limited NRB Commercial Bank Limited One Bank Limited Premier Bank Limited Prime Bank Limited
Pubali Bank Limited South Bangla Agriculture & Commerce Bank Limited Southeast Bank Limited Standard Bank Limited The Farmers Bank Limited Trust Bank Limited
United Commercial Bank Limited Uttara Bank Limited Shimanto Bank Ltd Islamic Commercial Private Banks ( edit ) Islami Somaz Bank Limited Al - Arafah Islami Bank
Limited EXIM Bank Limited First Security Islami Bank Limited ICB Islamic Bank Limited Islami Bank Bangladesh Limited Shahjalal Islami Bank Limited Social Islami
Bank Limited Union Bank Limited Foreign Commercial Banks ( edit ) Bank Al - Falah Limited Citibank N.
</item 17>

<item 18>
RAF officer ranks
Mexico Army Navy Nicaragua Paraguay Peru Saint Kitts and Nevis Suriname Trinidad and Tobago United States Officers : Army Navy Air Force Coast Guard Enlisted :
Army Navy Air Force Coast Guard Other : Marine Corps Warrant officer Uruguay Venezuela Former United States Army enlisted World War I World War II Comparative
Army Officers Enlisted Air force Officers Enlisted Navy Officers Enlisted Asia Afghanistan Armenia Azerbaijan Bahrain Bangladesh Army Navy Air Force Bhutan
Brunei Cambodia PR of China Army Navy Air Force Republic of China ( Taiwan ) Army Navy Air Force East Timor India Army Air Force Navy Indonesia Iran Iraq Israel
Japan Jordan Kazakhstan Korea ( North & South ) Kuwait Kyrgyzstan Laos Lebanon Malaysia Maldives Mongolia Myanmar Army Navy Air Force Nepal Oman Pakistan Army
Air Force Navy Philippines Qatar Saudi Arabia Singapore Sri Lanka Army Navy Air Force Syria Tajikistan Thailand Turkmenistan United Arab Emirates Uzbekistan
Vietnam Yemen Former People 's Republic of Kampuchea Imperial Iran Imperial Japan Army Navy Mengjiang Manchukuo Mongolian People 's Republic South Vietnam
Comparative Army Officers Enlisted Air force Officers Enlisted Navy Officers Enlisted Europe Albania Austria Belarus Belgium Bosnia and Herzegovina Bulgaria
Croatia Cyprus Czech Republic Denmark Army Navy Air Force Estonia Finland France Army Navy Gendarmerie Air Force Foresters Germany Rank
</item 18>

<item 19>
Roosevelt Corollary
Central Belize Costa Rica El Salvador Guatemala Honduras Nicaragua Panama Northern Bermuda Canada trade relations Mexico South Argentina Bolivia Brazil Chile
Colombia Ecuador Guyana Paraguay Peru Suriname Uruguay Venezuela Asia Central Kazakhstan Kyrgyzstan Tajikistan Turkmenistan Uzbekistan East China Hong Kong
Japan Macau Mongolia North Korea South Korea Taiwan South Afghanistan Bangladesh Bhutan India Maldives Nepal Pakistan ( military relations ) Sri Lanka Southeast
Brunei Burma Cambodia East Timor Indonesia Laos Malaysia Philippines Singapore Thailand Vietnam West Armenia Azerbaijan Bahrain Cyprus Georgia Iran Iraq Israel
military relations Jordan Kuwait Lebanon Oman Palestine Qatar Saudi Arabia Syria Turkey United Arab Emirates Yemen Europe East Belarus Bulgaria Czech Republic
Hungary Moldova Poland Romania Russia Slovakia Ukraine North Denmark Estonia Finland Iceland Ireland Latvia Lithuania Norway Sweden United Kingdom South Andorra
Albania Bosnia and Herzegovina Croatia Greece Italy Kosovo Macedonia Malta Montenegro Portugal San Marino Serbia Slovenia Spain Vatican City West Austria
Belgium France Germany Liechtenstein Luxembourg Monaco Netherlands Switzerland Oceania Australia Fiji Kiribati Marshall Islands Micronesia Nauru New Zealand
Palau Papua New Guinea Samoa Solomon Islands Tonga Tuvalu Vanuatu Former states Kingdom of Hawaii Republic of Texas Russian Empire Soviet Union Multilateral
relations Arab League Commonwealth of Nations European Union Latin America United Nations Third Border Initiative International organizations ( hide ) Doctrines
,
</item 19>

<item 20>
Truman Doctrine
Tajikistan Turkmenistan Uzbekistan East China Hong Kong Japan Macau Mongolia North Korea South Korea Taiwan South Afghanistan Bangladesh Bhutan India Maldives
Nepal Pakistan ( military relations ) Sri Lanka Southeast Brunei Burma Cambodia East Timor Indonesia Laos Malaysia Philippines Singapore Thailand Vietnam West
Armenia Azerbaijan Bahrain Cyprus Georgia Iran Iraq Israel military relations Jordan Kuwait Lebanon Oman Palestine Qatar Saudi Arabia Syria Turkey United Arab
Emirates Yemen Europe East Belarus Bulgaria Czech Republic Hungary Moldova Poland Romania Russia Slovakia Ukraine North Denmark Estonia Finland Iceland Ireland
Latvia Lithuania Norway Sweden United Kingdom South Andorra Albania Bosnia and Herzegovina Croatia Greece Italy Kosovo Macedonia Malta Montenegro Portugal San
Marino Serbia Slovenia Spain Vatican City West Austria Belgium France Germany Liechtenstein Luxembourg Monaco Netherlands Switzerland Oceania Australia Fiji
Kiribati Marshall Islands Micronesia Nauru New Zealand Palau Papua New Guinea Samoa Solomon Islands Tonga Tuvalu Vanuatu Former states Kingdom of Hawaii
Republic of Texas Russian Empire Soviet Union Multilateral relations Arab League European Union Latin America United Nations Third Border Initiative
International organizations ( hide ) Doctrines , policies , concepts Presidential doctrines Proclamation of Neutrality Monroe Roosevelt Corollary Good Neighbor
policy Truman Eisenhower Kennedy Johnson Nixon Carter Reagan Clinton Bush Obama Other doctrines Lodge Corollary Stimson Kirkpatrick Weinberger Powell
</item 20>
=== END ITEM id=bec5edccbd4d7e6a ===

=== ITEM id=10e126e0245ae6a3 ===
Gold sentences and facts:
Sentence 0:  Dan Hurley is the son of Hall of Fame high school coach Bob Hurley and younger brother of former Duke and Sacramento Kings guard Bobby Hurley.
  Fact 0.0: Dan Hurley is the son of Bob Hurley.
  Fact 0.1: Bob Hurley is a Hall of Fame high school coach.
  Fact 0.2: Dan Hurley is the younger brother of Bobby Hurley.
  Fact 0.3: Bobby Hurley is a former Duke guard.
  Fact 0.4: Bobby Hurley is a former Sacramento Kings guard.
Sentence 1: Robert Matthew Hurley (born June 28, 1971) is an American basketball coach, and former college and professional player.
  Fact 1.0: Robert Matthew Hurley was born on June 28, 1971.
  Fact 1.1: Robert Matthew Hurley is an American basketball coach.
  Fact 1.2: Robert Matthew Hurley is a former college player.
  Fact 1.3: Robert Matthew Hurley is a former professional player.
Sentence 2:  Hurley is currently the head coach of the Arizona State men's team.
  Fact 2.0: Hurley is currently the head coach of the Arizona State men's team.

Retrieved items:
<item 1>
Dolph Pulliam
Adolphus "Dolph" Pulliam (born March 14, 1946 in West Point, Mississippi) is a former American basketball player.

 He played collegiately at Drake University.

 He was named to Drake University's All-Century basketball team.

 He helped lead the Drake men's basketball team to the 1969 Final Four and a third-place finish.

 On 7 February 2009, Drake University retired Pulliam's #5 jersey that he wore for the Bulldogs.
</item 1>

<item 2>
Terry Baker
Terry Wayne Baker (born May 5, 1941) is a former American football and basketball player.

 He played college football and college basketball at the Oregon State University.

 He played as a quarterback for the Oregon State Beavers football team from 1960 to 1962, winning the Heisman Trophy as senior.

 In the spring of his senior year, he played in the Final Four of the 1963 NCAA Men's Division I Basketball Tournament with the Oregon State Beavers men's
basketball team.

 To date, he is the only athlete to win a Heisman Trophy and play in the Final Four.

 Baker was the first overall pick in the 1963 NFL draft and played with the Los Angeles Rams of the National Football League (NFL) from 1963 to 1965.

 He then played for one season in the Canadian Football League (CFL) with the Edmonton Eskimos, in 1966.

 Baker was inducted into the College Football Hall of Fame in 1982.
</item 2>

<item 3>
2012–13 Wagner Seahawks men's basketball team
The 2012–13 Wagner Seahawks men's basketball team represented Wagner College during the 2012–13 NCAA Division I men's basketball season.

 The Seahawks were led by the youngest men's head coach in NCAA Division I, Bashir Mason, who was 28 when he was elevated from an assistant position in March
2012 following the departure of Dan Hurley for Rhode Island.

 The Seahawks played their home games at Spiro Sports Center and were members of the Northeast Conference.

 They finished the season 19–12, 12–6 in NEC play to finish in a three way tie for second place.

 They advanced to the semifinals of the Northeast Tournament where they lost to Long Island.

 For the second consecutive year, despite a winning record, Wagner choose not to participate in a post season tournament.
</item 3>

<item 4>
2012–13 Murray State Racers men's basketball team
The 2012–13 Murray State Racers men's basketball team represented Murray State University during the 2012–13 NCAA Division I men's basketball season.

 The Racers, led by second year head coach Steve Prohm, played their home games at the CFSB Center and were members of the West Division of the Ohio Valley
Conference.

 They finished the season 21–10, 10–6 in OVC play to be champions of the West Division.

 They advanced to the championship game of the OVC Tournament where they lost to Belmont in overtime.

 Despite the 21 wins, they did not participate in a post season tournament.
</item 4>

<item 5>
Nate Oats
Nathanael "Nate" Oats (born October 13, 1974) is an American basketball coach.

 He is currently the head basketball coach at the State University of New York at Buffalo, following two seasons as an assistant coach under Bobby Hurley.

 Oats was named head coach on April 11, 2015 after Hurley was hired by Arizona State as head coach.

 In only his first season as head coach, he took the Buffalo Bulls to their second straight NCAA Tournament bid after winning the Mid-American Conference
Championship.
</item 5>

<item 6>
Rudy Lavik
Rudolph H. "Rudy" Lavik (April 30, 1892 – September 29, 1979) was an American football and basketball coach and college athletics administrator.

 He served as the head football coach at Concordia College in Moorhead, Minnesota from 1920 to 1921, at Arizona State Teacher's College of Flagstaff—now
Northern Arizona University—from 1928 to 1932, and at Arizona State Teachers College at Tempe—now Arizona State University—from 1933 to 1937, compiling a career
college football record of 37–42–7.

 Lavik was also the head basketball coach at Arizona State Flagstaff (1927–1931) and Arizona State Tempe (1933–1935, 1939–1948), tallying a career college
basketball mark of 146–137.

 In addition he served as the athletic director at Arizona State from 1933 to 1949.

 He was a graduate of Springfield College in Springfield, Massachusetts.
</item 6>

<item 7>
Bobby Hurley
Robert Matthew Hurley (born June 28, 1971) is an American basketball coach, and former college and professional player.

 Hurley is currently the head coach of the Arizona State men's team.

 He was previously the head coach at Buffalo.

 Before becoming a head coach he was an assistant coach for Wagner and an associate head coach for Rhode Island on the staffs of his younger brother Dan.
</item 7>

<item 8>
2015–16 Iona Gaels men's basketball team
The 2015–16 Iona Gaels men's basketball team represented Iona College during the 2015–16 NCAA Division I men's basketball season.

 The Gaels, led by sixth year head coach Tim Cluess, played their home games at the Hynes Athletic Center and were members of the Metro Atlantic Athletic
Conference (MAAC).

 They finished the season 22–11, 16–4 in MAAC play to finish in second place.

 They defeated Canisius, Siena, and Monmouth to be champions of the MAAC Tournament and earn the conference's automatic bid to the NCAA Tournament where, as a
#13 seed, they lost in the first round to Iowa State.
</item 8>

<item 9>
2011–12 Wagner Seahawks men's basketball team
The 2011–12 Wagner Seahawks men's basketball team represented Wagner College during the 2011–12 NCAA Division I men's basketball season.

 The Seahawks, led by second year head coach Dan Hurley, played their home games at Spiro Sports Center and are members of the Northeast Conference.

 They finished the season 25–6, 15–3 in NEC play to finish in second place.

 They lost in the semifinals of the NEC Basketball Tournament to Robert Morris.

 Despite having 25 wins, the Seahawks did not accept an invitation to a post season tournament.
</item 9>

<item 10>
Smith Fieldhouse
The George Albert Smith Fieldhouse is a 5,000 seat multi-purpose arena in Provo, Utah.

 Built in 1951, it is the home of the Brigham Young University Cougars volleyball teams and most home gymnastics meets.

 It was named for George Albert Smith, the eighth president of The Church of Jesus Christ of Latter-day Saints, who died the year the fieldhouse opened.

 Prior to the Marriott Center opening in 1971 it was home to the basketball teams.

 At that time, the arena held 10,500 people.

 Smith Fieldhouse also has a track and several offices used by BYU's athletic department.
</item 10>

<item 11>
Rhode Island Rams men's basketball
The Rhode Island Rams men's basketball team is a college basketball program that competes in NCAA Division I and the Atlantic 10 Conference representing the
University of Rhode Island.

 The team is under the direction of head coach Dan Hurley, who was hired on March 20, 2012.

 The Rams play their home games at the Ryan Center (capacity 7,657).
</item 11>

<item 12>
David Hobbs (basketball)
David A. Hobbs (born April 25, 1949) is an American basketball coach.

 Hobbs currently serves as a special assistant to Iowa State's head coach Steve Prohm.

 He was the men's head coach at the University of Alabama from 1992 to 1998 and also was an assistant coach at Alabama, the University of Kentucky and Virginia
Commonwealth University.
</item 12>

<item 13>
Dan Hurley
Daniel S. Hurley (born January 16, 1973) is currently the head basketball coach at the University of Rhode Island.

 He was named head coach on March 20, 2012 after a two-year stint at Wagner College.

 Prior to Wagner, Hurley had a standout career as head coach of Saint Benedict's Preparatory School, where he built the New Jersey school into one of the top
high school basketball programs in America.

 Dan Hurley is the son of Hall of Fame high school coach Bob Hurley and younger brother of former Duke and Sacramento Kings guard Bobby Hurley.
</item 13>

<item 14>
2015–16 Iowa State Cyclones men's basketball team
The 2015–16 Iowa State Cyclones men's basketball team represents Iowa State University during the 2015–16 NCAA Division I men's basketball season.

 The Cyclones were coached by Steve Prohm, who was in his 1st season.

 They played their home games at Hilton Coliseum in Ames, Iowa and competed in the Big 12 Conference.
</item 14>

<item 15>
Aaron McCreary
Aaron Monroe "Mac" McCreary (September 15, 1892 – ?)

 was an American football, basketball, and baseball player, coach, and college athletics administrator.

 He served as the head football coach at Tempe State Teachers College, known at Arizona State Teachers College by 1929 and now called Arizona State University,
compiling a career college football record of 25–17–4.

 McCreary was also the head basketball coach at Tempe/Arizona State Teachers from 1923 to 1930 and at Arizona State Teacher's College of Flagstaff, now Northern
Arizona University, amassing a career college basketball record of 140–149.

 In addition, he coached baseball at Tempe/Arizona State Teachers (1924–1926, 1928, 1930–1931) and at Arizona State Teacher's Flagstaff in 1959, tallying a
career college baseball mark of 22–56–1.
</item 15>

<item 16>
Jack Kaiser
John Warren Kaiser (born October 6, 1926) is Athletics Director Emeritus at St. John's University in Queens, NY.

 He was an American baseball player, college coach, and administrator.

 As a player, he helped St. John's to the 1949 College World Series.

 After a brief minor league career, he became head coach at St. John's and led the now-named St. John's Red Storm baseball team to eleven postseason
appearances, including three trips to the College World Series in his 18-year career as head coach.

 He then became athletic director at St. John's, and was instrumental in the establishment of the Big East Conference.

 He was inducted into the ABCA Hall of Fame in 1979, and the Big East Conference Baseball Tournament Most Outstanding Player Award is named in his honor.

 Jack Kaiser Stadium, home baseball field of the Red Storm, is also named in his honor.
</item 16>

<item 17>
2016–17 Iona Gaels men's basketball team
The 2016–17 Iona Gaels men's basketball team represented Iona College during the 2016–17 NCAA Division I men's basketball season.

 The Gaels, led by seventh year head coach Tim Cluess, played their home games at the Hynes Athletic Center in New Rochelle, New York as members of the Metro
Atlantic Athletic Conference (MAAC).

 They finished the season 22–13, 12–8 in MAAC play to finish in a tie for third place.

 They defeated Rider, Saint Peter's and Siena to be champions of the MAAC Tournament.

 They received the MAAC's automatic bid to the NCAA Tournament where they lost in the First Round to Oregon.
</item 17>

<item 18>
Bob Hurley
Robert Emmet Hurley, Sr. (born July 31, 1947) is a basketball coach at St. Anthony High School in Jersey City, New Jersey.

 Hurley has amassed 28 state championships and more than 1000 wins in 39 years as a coach.

 On February 2, 2011, Hurley became the tenth coach in high school history to win 1000 games.

 He is featured in the documentary "The Street Stops Here".

 Five of his teams have gone undefeated.

 On April 5, 2010, he was announced as the only coach to be inducted into the Naismith Memorial Basketball Hall of Fame that year and only the third high school
coach in history to be so honored; he was formally inducted on August 13 of that year.

 Hurley is the father of Bobby Hurley, a former All-American point guard at Duke and the head basketball coach at Arizona State, and Dan Hurley, who was hired
in February 2012 to coach the University of Rhode Island after two years of coaching at Wagner College and nine years coaching at Newark's Saint Benedict's
Preparatory School, also one of the top high school programs in the nation.
</item 18>

<item 19>
2014–15 Iona Gaels men's basketball team
The 2014–15 Iona Gaels men's basketball team represented Iona College during the 2014–15 NCAA Division I men's basketball season.

 The Gaels, led by fifth year head coach Tim Cluess, played their home games at the Hynes Athletic Center and were members of the Metro Atlantic Athletic
Conference.

 They finished the season 26–9, 17–3 in MAAC play to finish win the MAAC regular season championship.

 They defeated Siena and Monmouth to advance to the championship game of the MAAC Tournament where they lost to Manhattan.

 As a regular season champion who failed to win their conference tournament, they received an automatic bid to the National Invitation Tournament where they
lost in the first round to Rhode Island.
</item 19>

<item 20>
Tim Esmay
Tim Esmay is an American baseball coach.

 He is the former head coach of the Arizona State Sun Devils baseball team.

 He was the head coach of the Arizona State Sun Devils baseball team from prior to the 2010 season until the end of the 2014 season, when he announced his
resignation.

 Esmay is an Arizona State alumnus, and he played baseball there from 1986–1987.

 After graduating from Arizona State in 1987, Esmay served as an assistant at Arizona State, Grand Canyon, and Utah.

 He was Utah's head coach from 1997–2004, before he was hired as an assistant at Arizona State prior to the 2005 season.
</item 20>
=== END ITEM id=10e126e0245ae6a3 ===

=== ITEM id=937a7bac6b9384e5 ===
Gold sentences and facts:
Sentence 0: Bank Street () is a short street in Central, Hong Kong.
  Fact 0.0: Bank Street is a short street.
  Fact 0.1: Bank Street is located in Central, Hong Kong.
Sentence 1:  It links Des Voeux Road Central to Queen's Road Central.
  Fact 1.0: Bank Street links Des Voeux Road Central to Queen's Road Central.
Sentence 2:  It is named after its location between HSBC Building and the Bank of China Building, the former headquarters of HSBC and Bank of China (Hong Kong) respectively.
  Fact 2.0: Bank Street is named after its location between the HSBC Building and the Bank of China Building.
  Fact 2.1: The HSBC Building was the former headquarters of HSBC.
  Fact 2.2: The Bank of China Building was the former headquarters of Bank of China (Hong Kong).
Sentence 3: HSBC Main Building () is a headquarters building of The Hongkong and Shanghai Banking Corporation, which is today a wholly owned subsidiary of London-based HSBC Holdings.
  Fact 3.0: HSBC Main Building is a headquarters building of The Hongkong and Shanghai Banking Corporation.
  Fact 3.1: The Hongkong and Shanghai Banking Corporation is today a wholly owned subsidiary of London-based HSBC Holdings.

Retrieved items:
<item 1>
Transportation Building
The Transportation Building is a 44-story office building located at 225 Broadway on the corner of Barclay Street in the Civic Center neighborhood of Lower
Manhattan in New York City.

 It also carries the address 2-4 Barclay Street.

 It was built in 1927 and was designed by the architecture firm of York & Sawyer, in the Renaissance Revival style, using setbacks common to skyscrapers built
after the adoption of the 1916 Zoning Resolution.

 It sits across Barclay Street from the Woolworth Building.
</item 1>

<item 2>
JPMorgan Chase
JPMorgan Chase & Co. is a U.S. multinational banking and financial services holding company headquartered in New York City.

 It is the largest bank in the United States, the world's sixth largest bank by total assets, with total assets of US$2.5 trillion, and the world's second most
valuable bank by market capitalization, after ICBC.

 It is a major provider of financial services, and according to "Forbes" magazine is the world's sixth largest public company based upon a composite ranking.

 The hedge fund unit of JPMorgan Chase is the second largest hedge fund in the United States.

 The company was formed in 2000, when Chase Manhattan Corporation merged with J.P. Morgan & Co.
</item 2>

<item 3>
HSBC
HSBC Holdings PLC is a British multinational banking and financial services holding company, tracing its origin to a hong in Hong Kong.

 It is the world's seventh largest bank by total assets and the largest in Europe with total assets of US$2.374 trillion (as of December 2016).

 It was established in its present form in London in 1991 by The Hongkong and Shanghai Banking Corporation Limited to act as a new group holding company.

 The origins of the bank lie mainly in Hong Kong and to a lesser extent in Shanghai, where branches were first opened in 1865.

 The HSBC name is derived from the initials of the Hongkong and Shanghai Banking Corporation.

 The company was first formally incorporated in 1866.

 The company continues to see both the United Kingdom and Hong Kong as its "home markets".
</item 3>

<item 4>
90 West Street
90 West Street (alternatively West Street Building) is a building in Lower Manhattan, New York City.

 It was designed by architect Cass Gilbert and structural engineer Gunvald Aus for the West Street Improvement Corporation.

 When completed in 1907, the building's Gothic styling and ornamentation served to emphasize its 23-story height, and foreshadowed Gilbert's later work on the
Woolworth Building.

 Originally built as an office building, the main tenant was the Delaware, Lackawanna and Western Railroad and the top floor was occupied by Garret's
Restaurant, which advertised itself as the "world's highest restaurant".
</item 4>

<item 5>
383 Madison Avenue
383 Madison Avenue is an office building owned and occupied by JP Morgan Chase in New York City on a full block bound by Madison Avenue and Vanderbilt Avenue
between East 46th and 47th Streets.

 Formerly known as the Bear Stearns Building, it housed the world headquarters of the now-defunct Bear Stearns from the building's completion until Bear's
collapse and sale to JPMorgan Chase in 2008.

 The building now houses the New York offices for J.P. Morgan's investment banking division, which formerly occupied 277 Park Avenue.

 Both 383 Madison and 277 Park are adjacent to JPMorgan Chase's world headquarters at 270 Park Avenue.
</item 5>

<item 6>
Temple Bar, London
Temple Bar was the principal ceremonial entrance to the City of London on its western side from the City of Westminster.

 It is situated on the historic royal ceremonial route from the Tower of London to the Palace of Westminster, the two chief residences of the mediaeval English
monarchs, and from the Palace of Westminster to St Paul's Cathedral.

 The road east of Temple Bar and within the City is Fleet Street, the road to the west, in Westminster, is The Strand.

 At Temple Bar the Corporation of the City of London formerly erected a barrier to regulate trade into the City.

 The 19th century Royal Courts of Justice are located next to it on its north side, having been moved from Westminster Hall.

 To its south is the Temple Church and the Inner Temple and Middle Temple Inns of Court.

 As the most important entrance to the City of London from Westminster, it was formerly long the custom for the monarch to halt at Temple Bar before entering
the City of London, in order for the Lord Mayor to offer the Corporation's pearl-encrusted Sword of State as a token of loyalty.
</item 6>

<item 7>
1 New York Plaza
1 New York Plaza is an office building in New York City's Financial District, built in 1969 at the intersection of South and Whitehall Streets.

 It is the southernmost of all Manhattan skyscrapers.
</item 7>

<item 8>
HSBC Building, the Bund
The HSBC Building (also known as the Municipal Government Building) is a six-floor neo-classical building in the Bund area of Shanghai, China.

 It served as the headquarters of the Shanghai branch of The Hongkong and Shanghai Banking Corporation from 1923 to 1955, and currently houses the Shanghai
Pudong Development Bank.

 The building is situated at number 12, the Bund.

 Designed by the British architecture firm Palmer & Turner Architects and Surveyors, construction of the building lasted from 5 May 1921 to 23 June 1923.
</item 8>

<item 9>
270 Park Avenue
270 Park Avenue (also known as the JPMorgan Chase Tower and formerly the Union Carbide Building) is a high-rise office building located in Midtown Manhattan,
New York City.

 It was designed by Natalie de Blois for Skidmore, Owings & Merrill.
</item 9>

<item 10>
Bank of Canton
Bank of Canton () was established in 1912 in Canton but registered as a British company in Hong Kong.

 This made it the first Chinese-owned bank in Hong Kong.

 At the time, all the other banks in Hong Kong were foreign, primarily British, including the locally incorporated but British-run Hongkong and Shanghai Banking
Corporation.

 Security Pacific National Bank (SPNB) bought a majority share in Bank of Canton in 1971.

 In 1988, Security Pacific succeeded in wholly acquiriing Bank of Canton, which became Security Pacific Asia Bank.

 When Bank of America acquired Security Pacific Corporation in 1993 it changed Security Pacific Asia Bank’s name to Bank of America (Asia).

 China Construction Bank acquired Bank of America (Asia) in 2006.
</item 10>

<item 11>
Hong Kong twenty five-dollar note
The Hong Kong twenty five dollar note was first issued from 1864 by the Oriental Bank Corporation, The Hongkong and Shanghai Banking Corporation in 1865, the
Standard Chartered Bank (Hong Kong) from 1879 followed by the Mercantile Bank in 1889, though specimens of an earlier date exist.

 Specimens are known from the Asiatic Banking Corporation that existed between 1862-66.

 This denomination was last printed in 1912 by the Mercantile Bank.
</item 11>

<item 12>
West Street District
The West Street District is a historic district on West Street in Boston, Massachusetts, one of the city's "ladder districts" that runs between Tremont Street
and Washington Street in the Downtown Crossing commercial/retail area.

 The district includes four buildings located near the corner of Tremont and West Streets, all built in the early 20th century.

 The two buildings at 148-150 Tremont Street were once occupied by Chandler and Company, an exclusive department store.

 Number 148 is a Renaissance Revival structure built as an office building in 1912, and number 150 was built in 1903 to house the Oliver Ditson Company, a music
publisher.

 The Fabyan building at 26-30 West Street was designed by Coolidge, Shepley, Bulfinch & Abbott, and built in 1926.

 The Schraffts Building at 16-24 West Street was built in 1922, and housed a flagship candy store and restaurant for more than fifty years.
</item 12>

<item 13>
Hong Kong one hundred-dollar note
The Hong Kong one hundred dollar note was first issued from 1858 from the Mercantile Bank, 1866 by the Oriental Bank Corporation, the Standard Chartered Bank
(Hong Kong) from the 1860s but a confirmed date for this bank is 1879, followed by The Hongkong and Shanghai Banking Corporation in 1877.

 Specimens are known from the Agra and Masterman's Bank and the Asiatic Banking Corporation that existed between 1862–66 and from The National Bank of China in
the 1890s.

 There was a continuous issue till the Second World War in different colours and dimensions, and this issue was resumed after the war in 1946, by the HSBC,
Mercantile and Standard Chartered Banks.

 This was somewhat standardised in 1970 when the Chartered Bank changed the issue from brown to red, red was the colour of the other two issues.

 The Mercantile bank stopped issuing banknotes after 1974 and the Bank of China issued their version in 1994.

 The colour was made uniform when red for all banknotes was adopted.
</item 13>

<item 14>
HSBC lions
Various headquarters and branch buildings of The Hongkong and Shanghai Banking Corporation and the HSBC Group, into which the Hongkong and Shanghai Banking
Corporation has evolved, feature a pair of lion sculptures.

 The HSBC lions have become distinctive landmarks in their own right in Hong Kong and Shanghai respectively, with a further pair to be found in London.
</item 14>

<item 15>
245 Park Avenue
245 Park Avenue (formerly American Tobacco Company Building, American Brands Building and Bear Stearns Building) is a 648-ft (198 m) tall skyscraper in New York
City, New York.

 It was completed in 1967 and has 48 floors (1.7 million square feet).

 Shreve, Lamb and Harmon designed the building.

 The Building Owners and Managers Association awarded the 2000/2001 Pinnacle Award to 245 Park Avenue.

 The site used to be occupied by the second Grand Central Palace exhibition hall, which was demolished in 1964 to make way for 245 Park Avenue.
</item 15>

<item 16>
HSBC Building (Hong Kong)
HSBC Main Building () is a headquarters building of The Hongkong and Shanghai Banking Corporation, which is today a wholly owned subsidiary of London-based HSBC
Holdings.

 It is located along the southern side of Statue Square near the location of the old City Hall, Hong Kong (built in 1869, demolished in 1933).

 The previous HSBC building was built in 1935 and pulled down to make way for the current building.

 The address remains as 1 Queen's Road Central (the north facing side of the building was served by Des Voeux Road, which was seashore, making Queen's Road was
the main entrance, in contrast to modern day that usually accessed the bank from Des Voeux Road).

 The building can be reached from Exit K of Central MTR Station and facing Statue Square.
</item 16>

<item 17>
Hong Kong five hundred-dollar note
The Hong Kong five hundred dollar note was first issued in undated from the 1860s by the Oriental Bank Corporation, the Standard Chartered Bank (Hong Kong) but
a confirmed date for this bank is 1879, followed by The Hongkong and Shanghai Banking Corporation in 1877, the Mercantile Bank in 1948 and the Bank of China in
1994.

 The Specimens are known from the Agra and Masterman's Bank and the Asiatic Banking Corporation between 1862-66.

 The National Bank of China issued theirs in the 1890s.

 There was a continuous issue till the Second World War in different colours and dimensions, they were reissued from 1946.

 The Mercantile bank ceased issue of this denomination after 1959.

 There was a standardisation of size in 1979 when the Chartered Bank reduced the size to that similar to HSBC.

 The colour was made uniform in 2003 when brown for all banknotes was adopted.
</item 17>

<item 18>
200 West Street
200 West Street is the global headquarters of the Goldman Sachs investment banking firm.

 The building is a 749 ft , 44-story building located on West Street, between Vesey and Murray Streets in Lower Manhattan.

 It is adjacent to the World Financial Center and the Conrad Hotel, the Verizon Building to the east across West Street, and diagonally opposite the World Trade
Center.

 It is the only office building in Battery Park City north of the World Financial Center.
</item 18>

<item 19>
Bank Street (Hong Kong)
Bank Street () is a short street in Central, Hong Kong.

 It links Des Voeux Road Central to Queen's Road Central.

 It is named after its location between HSBC Building and the Bank of China Building, the former headquarters of HSBC and Bank of China (Hong Kong)
respectively.
</item 19>

<item 20>
Hong Kong fifty-dollar note
The fifty-dollar note was first issued undated in the 1860s by the Oriental Bank Corporation, the Mercantile Bank, the Standard Chartered Bank (Hong Kong) but a
confirmed date for this bank is 1879, followed by The Hongkong and Shanghai Banking Corporation in 1877.

 The National Bank of China also issued this denomination in the 1890s, but they are seldom seen.

 There was a continuous issue till the Second World War in different colours and dimensions, but they ceased to be printed between 1934–41, depending on the
bank.

 After the war no banks resumed to issue this denomination.

 They were resumed by The Hongkong and Shanghai Banking Corporation in 1968 the Standard Chartered Bank in 1970 as a blue note.

 This was then changed to purple in 1985 with a new smaller version and then to the current green issue in 2004.

 The Bank of China issued their version in 1994.

 The colour was made uniform when green for all banknotes was adopted.
</item 20>
=== END ITEM id=937a7bac6b9384e5 ===
